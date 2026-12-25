"""Export and verify the three published encoders locally. Never uploads files."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoFeatureExtractor, AutoModel, Wav2Vec2FeatureExtractor

from modeling_seprq import SepRQConfig, SepRQModel
from seprq import SepRQEncoder


SOURCE = "SepRQ/SepRQ"
REVISION = "9268e650fc222336cc8b944f3b4cf7effc704573"
VARIANTS = {
    "seprq-2spk": ("SepRQ", 2, "global"),
    "seprq-3spk": ("SepRQ", 3, "global"),
    "bestrq-50hz": ("BestRQ_50Hz", 2, "sentence"),
}
YAML = Path(__file__).resolve().parents[1] / "src" / "seprq" / "seprq_inference.yaml"


def export(name, output, downloads):
    legacy_name, streams, normalization = VARIANTS[name]

    def source_file(repo_id, filename):
        if filename == "seprq_inference.yaml":
            return str(YAML)
        if downloads is not None:
            return str(downloads / ("seprq-preview-" + filename.replace("/", "_")))
        return hf_hub_download(repo_id, filename, revision=REVISION)

    with patch("seprq.hf_hub_download", source_file):
        reference = SepRQEncoder(legacy_name, streams=streams, repo_id=SOURCE, device="cpu")

    model = SepRQModel(SepRQConfig(normalization=normalization)).eval()
    model.load_state_dict(reference.state_dict(), strict=True)
    SepRQConfig.register_for_auto_class()
    SepRQModel.register_for_auto_class("AutoModel")
    model.save_pretrained(output, safe_serialization=True)
    Wav2Vec2FeatureExtractor(
        sampling_rate=16000, do_normalize=False, return_attention_mask=True
    ).save_pretrained(output)
    del model

    extractor = AutoFeatureExtractor.from_pretrained(output, local_files_only=True)
    model = AutoModel.from_pretrained(output, trust_remote_code=True, local_files_only=True)
    generator = torch.Generator().manual_seed(7)
    waveforms = [(torch.randn(n, generator=generator) * 0.1).numpy() for n in (16000, 10123)]
    with torch.inference_mode():
        for audio, padding in ((waveforms[0], False), (waveforms, True)):
            inputs = extractor(audio, sampling_rate=16000, padding=padding, return_tensors="pt")
            values = inputs.input_values
            lengths = inputs.attention_mask.sum(-1) / values.shape[-1]
            expected = reference.hidden_states(values, lengths)
            actual = model(**inputs, output_hidden_states=True)
            assert len(actual.hidden_states) == len(expected) == 13
            for expected_state, actual_state in zip(expected, actual.hidden_states):
                torch.testing.assert_close(actual_state, expected_state)
            torch.testing.assert_close(model(**inputs).last_hidden_state, expected[-1])
            assert actual.last_hidden_state.shape[-1] == 576
            print(f"{name}: {tuple(actual.last_hidden_state.shape)}, 13 matching states", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--downloads", type=Path, help="Use staged source checkpoints")
    parser.add_argument("--variant", choices=VARIANTS, action="append")
    args = parser.parse_args()
    torch.set_num_threads(2)
    for variant in args.variant or VARIANTS:
        export(variant, args.output / variant, args.downloads)
