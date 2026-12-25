import torch
from speechbrain.lobes.features import Fbank
from speechbrain.lobes.models.convolution import ConvolutionFrontEnd
from speechbrain.lobes.models.transformer.TransformerASR import EncoderWrapper, TransformerASR
from speechbrain.processing.features import InputNormalization
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import BaseModelOutput
from transformers.modeling_utils import no_init_weights


class SepRQConfig(PretrainedConfig):
    model_type = "seprq"

    def __init__(self, normalization="global", **kwargs):
        super().__init__(**kwargs)
        if normalization not in ("global", "sentence"):
            raise ValueError(f"Unknown normalization: {normalization!r}")
        self.normalization = normalization
        self.hidden_size = 576
        self.num_hidden_layers = 12


class SepRQModel(PreTrainedModel):
    config_class = SepRQConfig
    main_input_name = "input_values"

    @classmethod
    def get_init_context(cls, is_quantized, _is_ds_init_called):
        # SpeechBrain probes CNN shapes with real tensors during construction.
        return [no_init_weights()]

    def __init__(self, config):
        super().__init__(config)
        self.melspec = Fbank(
            sample_rate=16000, n_fft=400, n_mels=80, win_length=25, hop_length=10
        )
        self.cnn = ConvolutionFrontEnd(
            input_shape=(8, 10, 80),
            num_blocks=2,
            num_layers_per_block=1,
            out_channels=(128, 32),
            kernel_sizes=(3, 3),
            strides=(2, 1),
            residuals=(False, False),
        )
        self.wrapper = EncoderWrapper(
            TransformerASR(
                input_size=1280,
                tgt_vocab=5000,
                d_model=config.hidden_size,
                nhead=8,
                num_encoder_layers=config.num_hidden_layers,
                num_decoder_layers=0,
                d_ffn=2048,
                dropout=0.0,
                activation=torch.nn.GELU,
                conformer_activation=torch.nn.GELU,
                encoder_module="conformer",
                attention_type="RoPEMHA",
                normalize_before=True,
                causal=False,
                layerdrop_prob=0.0,
                output_hidden_states=True,
            )
        )
        if config.normalization == "sentence":
            self.normalizer = InputNormalization(norm_type="sentence")
        else:
            self.register_buffer("running_mean", torch.zeros(80))
            self.register_buffer("running_std", torch.ones(80))
        self.post_init()

    def forward(
        self, input_values, attention_mask=None, output_hidden_states=None, return_dict=None
    ):
        output_hidden_states = (
            self.config.output_hidden_states
            if output_hidden_states is None else output_hidden_states
        )
        return_dict = self.config.use_return_dict if return_dict is None else return_dict
        if attention_mask is None:
            lengths = input_values.new_ones(input_values.shape[0])
        else:
            lengths = attention_mask.sum(dim=-1).to(input_values.dtype) / input_values.shape[-1]

        features = self.melspec(input_values)
        if self.config.normalization == "sentence":
            features = self.normalizer(features, lengths)
        else:
            features = (features - self.running_mean) / self.running_std

        # Match SepRQEncoder: its last layer is taken before the encoder's final norm.
        _, states = self.wrapper(self.cnn(features), lengths)
        last_hidden_state = states[-1]
        hidden_states = tuple(states) if output_hidden_states else None
        if not return_dict:
            return (last_hidden_state, hidden_states) if output_hidden_states else (last_hidden_state,)
        return BaseModelOutput(last_hidden_state=last_hidden_state, hidden_states=hidden_states)
