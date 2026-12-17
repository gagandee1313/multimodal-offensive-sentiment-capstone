# model.py
import torch
import torch.nn as nn
from argparse import Namespace
from transformers import VideoMAEModel, WhisperModel
from .additional_modules import LSTM_fc, Conv1d_fc, FC_head, Gate_Attention

class Multimodal_LLM(nn.Module):

    def __init__(self, batch_size, config, tokenizer, adapter_llm):
        super(Multimodal_LLM, self).__init__()

        self.config = config
        self.batch_size = batch_size
        self.tokenizer = tokenizer

        # Ensure tokenizer has pad token
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = "right"

        # output multimodal sequence length used for combining with text
        self.output_seq_len = min(self.config.image_seq_len,
                                  self.config.audio_seq_len,
                                  self.config.video_seq_len,
                                  self.config.min_mm_seq_len)

        # --- Encoders (call them correctly later) ---
        # VideoMAEModel expects pixel_values=... argument
        self.video_encoder = VideoMAEModel.from_pretrained(config.video_encoder)

        # WhisperModel - we'll use its encoder; keep the model object for clarity
        self.audio_model = WhisperModel.from_pretrained(config.audio_encoder)

        # Adapter LLM (e.g., RoBERTa, GPT2, etc.)
        self.adapter_llm = adapter_llm

        # Choose between LSTM-based or Conv1d-based projection to LLM embedding dim
        if self.config.lstm_or_conv:
            self.transform_audio_to_hidden = LSTM_fc(input_size=self.config.audio_dim,
                                                     hidden_size=self.config.audio_dim,
                                                     num_layers=self.config.lstm_num_layers,
                                                     output_seq_len=self.output_seq_len,
                                                     output_size=self.config.llm_embed_dim)
            self.transform_video_to_hidden = LSTM_fc(input_size=self.config.video_dim,
                                                     hidden_size=self.config.video_dim,
                                                     num_layers=self.config.lstm_num_layers,
                                                     output_seq_len=self.output_seq_len,
                                                     output_size=self.config.llm_embed_dim)
        else:
            self.transform_audio_to_hidden = Conv1d_fc(encoder_embed_dim=self.config.audio_dim,
                                                       llm_embed_dim=self.config.llm_embed_dim,
                                                       kernel_size=self.config.audio_conv_kernel,
                                                       stride=self.config.audio_conv_stride,
                                                       padding=self.config.audio_conv_padding)
            self.transform_video_to_hidden = Conv1d_fc(encoder_embed_dim=self.config.video_dim,
                                                       llm_embed_dim=self.config.llm_embed_dim,
                                                       kernel_size=self.config.video_conv_kernel,
                                                       stride=self.config.video_conv_stride,
                                                       padding=self.config.video_conv_padding)

        # Cross-attention layers: queries will be audio/video; keys/values will be text token embeddings
        # MultiheadAttention expects embed_dim and number of heads
        self.video_align_attention = nn.MultiheadAttention(self.config.llm_embed_dim,
                                                           self.config.attention_heads * 2,
                                                           dropout=self.config.attn_dropout,
                                                           add_bias_kv=self.config.is_add_bias_kv,
                                                           add_zero_attn=self.config.is_add_zero_attn)
        self.audio_align_attention = nn.MultiheadAttention(self.config.llm_embed_dim,
                                                           self.config.attention_heads * 2,
                                                           dropout=self.config.attn_dropout,
                                                           add_bias_kv=self.config.is_add_bias_kv,
                                                           add_zero_attn=self.config.is_add_zero_attn)

        # Fusion, heads and losses
        self.gate_fusion = Gate_Attention(num_hidden_a=self.config.llm_embed_dim,
                                          num_hidden_b=self.config.llm_embed_dim,
                                          num_hidden=self.config.llm_embed_dim)

        self.offensive_head = FC_head(num_classes=2, hidden_dim=64,
                                      llm_embed_dim=self.config.llm_output_dim,
                                      add_pooling=self.config.add_pooling)
        self.offensive_levels_head = FC_head(num_classes=3, hidden_dim=128,
                                             llm_embed_dim=self.config.llm_output_dim,
                                             add_pooling=self.config.add_pooling)
        self.sentiment_head = FC_head(num_classes=3, hidden_dim=128,
                                      llm_embed_dim=self.config.llm_output_dim,
                                      add_pooling=self.config.add_pooling)

        self.criterion_offensive = nn.CrossEntropyLoss()
        self.criterion_offensive_level = nn.CrossEntropyLoss()
        self.criterion_sentiment = nn.CrossEntropyLoss()

    def forward(self, inputs):
        """
        inputs is expected to be a dict containing:
            - input_ids: LongTensor [batch, seq_text]
            - attention_mask: LongTensor [batch, seq_text]
            - token_type_ids: LongTensor [batch, seq_text]  (optional/kept for consistency)
            - audio: FloatTensor suitable for Whisper encoder (e.g., [batch, seq_audio, feat_dim] or input_features)
            - video: FloatTensor suitable for VideoMAEModel (i.e., pixel_values) [batch, clip_len, 3, H, W]
            - offensive, offensive_level, sentiment : target labels (LongTensors)
        """
        batch_size = inputs["input_ids"].shape[0]

        # Create special token ids (bos/sep/eos)
        bos = torch.ones([batch_size, 1], dtype=torch.int64, device=self.config.device) * self.tokenizer.bos_token_id
        sep = torch.ones([batch_size, 1], dtype=torch.int64, device=self.config.device) * self.tokenizer.eos_token_id
        eos = torch.ones([batch_size, 1], dtype=torch.int64, device=self.config.device) * self.tokenizer.eos_token_id

        # Masks for those tokens
        attention_mask_bos = torch.ones([batch_size, 1], dtype=torch.int64, device=self.config.device)
        attention_mask_multimodal = torch.ones([batch_size, self.output_seq_len + 1], dtype=torch.int64, device=self.config.device)
        attention_mask_eos = torch.zeros([batch_size, 1], dtype=torch.int64, device=self.config.device)

        # token type ids
        token_type_ids_bos = torch.zeros([batch_size, 1], dtype=torch.int64, device=self.config.device)
        token_type_ids_multimodal = torch.zeros([batch_size, self.output_seq_len + 1], dtype=torch.int64, device=self.config.device)
        token_type_ids_eos = torch.ones([batch_size, 1], dtype=torch.int64, device=self.config.device)

        # Raw text inputs
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        token_type_ids = inputs.get("token_type_ids", torch.zeros_like(input_ids))

        # --- Adapter LLM embeddings for the text portion ---
        # For RoBERTa-like adapters:
        # text_embeds: [batch, seq_text, embed_dim]
        text_embeds = self.adapter_llm.embeddings.word_embeddings(input_ids)

        # (Optional) For GPT2 style LLMs you'd do:
        # text_embeds = self.adapter_llm.wte(input_ids)

        # --- MULTIMODAL ENCODING ---
        # Call encoders correctly with their expected keyword arguments.

        # VideoMAE expects pixel_values=...
        # Note: inputs["video"] should be a tensor shaped appropriately for the preprocessor
        # e.g., [batch, num_frames, 3, H, W] or [batch, 3, H, W] depending on how you processed it.
        # The VideoMAEModel returns an object with .last_hidden_state: [batch, seq_v, hidden_dim]
        video_encoder_out = self.video_encoder(pixel_values=inputs["video"]).last_hidden_state

        # Whisper: use audio_model.encoder with input_features=...
        # audio_model.encoder(...) returns an output with .last_hidden_state: [batch, seq_a, hidden_dim]
        # If your audio is raw waveforms, you should pre-process using WhisperFeatureExtractor to get input_features.
        audio_encoder_out = self.audio_model.encoder(input_features=inputs["audio"]).last_hidden_state

        # Project encoder outputs to match LLM embed dim (via LSTM or Conv1d projection modules)
        video_encoder_out = self.transform_video_to_hidden(video_encoder_out)  # expected => [batch, seq_mm, llm_embed_dim]
        audio_encoder_out = self.transform_audio_to_hidden(audio_encoder_out)  # expected => [batch, seq_mm, llm_embed_dim]

        # --- CROSS-ATTENTION between multimodal streams and text embeddings ---
        # MultiheadAttention expects (seq_len, batch, embed_dim)
        # We'll use text_embeds as key and value and video/audio as queries.

        # transpose to (seq_len_mm, batch, embed_dim)
        video_q = video_encoder_out.transpose(0, 1).contiguous()
        audio_q = audio_encoder_out.transpose(0, 1).contiguous()

        # use text_embeds as key & value: transpose to (seq_text, batch, embed_dim)
        text_kv = text_embeds.transpose(0, 1).contiguous()

        # Cross-attention: queries=video/audio, key/value=text
        video_attn_out = self.video_align_attention(query=video_q, key=text_kv, value=text_kv)[0]
        audio_attn_out = self.audio_align_attention(query=audio_q, key=text_kv, value=text_kv)[0]

        # transpose back to (batch, seq_mm, embed_dim)
        video_encoder_out = video_attn_out.transpose(0, 1).contiguous()
        audio_encoder_out = audio_attn_out.transpose(0, 1).contiguous()

        # Fuse audio & video via Gate_Attention -> result has shape (batch, seq_mm, embed_dim)
        level_2 = self.gate_fusion(video_encoder_out, audio_encoder_out)

        # --- special token embeddings for LLM ---
        bos_embeds = self.adapter_llm.embeddings.word_embeddings(bos)
        sep_embeds = self.adapter_llm.embeddings.word_embeddings(sep)
        eos_embeds = self.adapter_llm.embeddings.word_embeddings(eos)

        # For GPT2 style:
        # bos_embeds = self.adapter_llm.wte(bos)
        # sep_embeds = self.adapter_llm.wte(sep)
        # eos_embeds = self.adapter_llm.wte(eos)

        # Now combine embeddings to create the full input embeddings sequence to the LLM:
        # [ BOS ] + [ multimodal tokens (level_2) + SEP ] + [ original text tokens ] + [ EOS ]
        # Ensure dimensions align: concat on seq dimension (dim=1)
        # shapes:
        #  bos_embeds: [batch, 1, embed_dim]
        #  level_2:    [batch, seq_mm, embed_dim]
        #  sep_embeds: [batch, 1, embed_dim]
        #  text_embeds:[batch, seq_text, embed_dim]
        #  eos_embeds: [batch, 1, embed_dim]

        text_embeds_combined = torch.cat([bos_embeds, level_2, sep_embeds, text_embeds, eos_embeds], dim=1)

        # Combine attention masks to match the new sequence:
        attention_mask = torch.cat([attention_mask_bos, attention_mask_multimodal, attention_mask, attention_mask_eos], dim=1)

        # Combine token_type_ids similarly (even if not used by some LLMs)
        token_type_ids = torch.cat([token_type_ids_bos, token_type_ids_multimodal, token_type_ids, token_type_ids_eos], dim=1)

        # Pass the embeddings into the adapter LLM using inputs_embeds (not input_ids)
        # Many HF models accept inputs_embeds and attention_mask.
        llm_outputs = self.adapter_llm(inputs_embeds=text_embeds_combined, attention_mask=attention_mask).last_hidden_state

        outputs = {}
        flag = False

        if self.config.offensive_bool:
            offensive_logits = self.offensive_head(llm_outputs)
            outputs["offensive"] = offensive_logits
            if not flag:
                outputs["loss"] = self.criterion_offensive(offensive_logits, inputs["offensive"])
                flag = True

        if self.config.offensive_level_bool:
            offensive_level_logits = self.offensive_levels_head(llm_outputs)
            outputs["offensive_level"] = offensive_level_logits
            if not flag:
                outputs["loss"] = self.criterion_offensive_level(offensive_level_logits, inputs["offensive_level"])
                flag = True
            else:
                outputs["loss"] += self.criterion_offensive_level(offensive_level_logits, inputs["offensive_level"])

        if self.config.sentiment_bool:
            sentiment_logits = self.sentiment_head(llm_outputs)
            outputs["sentiment"] = sentiment_logits
            if not flag:
                outputs["loss"] = self.criterion_sentiment(sentiment_logits, inputs["sentiment"])
                flag = True
            else:
                outputs["loss"] += self.criterion_sentiment(sentiment_logits, inputs["sentiment"])

        return outputs
