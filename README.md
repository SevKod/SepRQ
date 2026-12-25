<p align="center">
  <img src="https://raw.githubusercontent.com/SevKod/SepRQ/main/assets/seprq-logo-card.png" alt="SepRQ" width="760">
</p>

<p align="center">
  <a href="https://www.univ-tln.fr/">Université de Toulon</a> ·
  <a href="https://www.lis-lab.fr/">LIS</a> ·
  <a href="https://www.cnrs.fr/">CNRS</a> ·
  <a href="https://www.centralesupelec.fr/ills">ILLS</a> ·
  <a href="https://www.pyannote.ai/">pyannoteAI</a>
</p>

<p align="center">
  📄 <a href="https://arxiv.org/abs/2610.04690"><b>Paper</b></a> &nbsp;·&nbsp;
  🌐 <a href="https://sevkod.github.io/SepRQ/"><b>Website</b></a> &nbsp;·&nbsp;
  🤗 <a href="https://huggingface.co/SevKod/SepRQ"><b>Hugging Face</b></a> &nbsp;·&nbsp;
  💻 <a href="https://github.com/SevKod/SepRQ"><b>GitHub</b></a>
</p>

🗣️ This framework is intended to provide an easy, ready-to-use and strong
**SepRQ** feature extractor for 🍸 cocktail-party 🍸 and multi-talker
conversational scenarios 🔀 👥, while also facilitating the use of other feature
extractors from the literature. You can use the ready-to-use models to process
**your own audio** across many cocktail-party speech tasks, both with and without
speaker enrollment.

---

**For an interactive overview, examples, and audio results, use the [SepRQ website](https://sevkod.github.io/SepRQ/).**

---

## Quick navigation

- [Feature extraction](#feature-extraction)
- [Architecture](#architecture)
- [Results](#results)
- [Run a task](#run-a-task)

## Feature extraction

Load the encoder with Transformers to extract features from **your own audio**.
Install `torch`, `torchaudio`, `speechbrain>=1.0.3`, and `transformers>=4.57,<5`.

```python
from transformers import AutoFeatureExtractor, AutoModel

extractor = AutoFeatureExtractor.from_pretrained("SepRQ/seprq-2spk")
model = AutoModel.from_pretrained("SepRQ/seprq-2spk", trust_remote_code=True)

# ❄️ Frozen feature extraction
model.requires_grad_(False).eval()  # or True for 🔥 fine-tuning

waveform = ...  # One-dimensional mono float waveform at 16 kHz
inputs = extractor(waveform, sampling_rate=16_000, return_tensors="pt")

outputs = model(**inputs, output_hidden_states=True)

last_hidden_state = outputs.last_hidden_state  # (1, frames, 576), one frame every 20 ms
hidden_states = list(outputs.hidden_states)  # List of 13 tensors, each (1, num_frames, 576)
```

For 🔥 fine-tuning, change `False` to `True` in the snippet. Gradients flow through the encoder while it stays in eval mode.

For uneven batches, pass a list of mono waveforms with `padding=True` and forward the returned attention mask via `model(**inputs)`.

You can also load the encoder from the `seprq` package (`pip install seprq`).

```python
from seprq import SepRQEncoder
model = SepRQEncoder("SepRQ", streams=2)

wav = "hf.co/SepRQ/SepRQ/blob/main/ex/mix.wav"
# wav = "path/to/your_audio.wav"
features = model(wav)
```

### Available models

| Name | Model ID | Layers | Dim |
|---|---|---:|---:|
| ⭐ SepRQ (2 speakers) ⭐ | [`SepRQ/seprq-2spk`](https://huggingface.co/SepRQ/seprq-2spk) | 12 | 576 |
| ⭐ SepRQ (3 speakers) ⭐ | [`SepRQ/seprq-3spk`](https://huggingface.co/SepRQ/seprq-3spk) | 12 | 576 |
| BestRQ (50 Hz) | [`SepRQ/bestrq-50hz`](https://huggingface.co/SepRQ/bestrq-50hz) | 12 | 576 |

<a id="architecture"></a>

## 🔀 SepRQ: separation as the pretext task

SepRQ swaps masked prediction for pseudo source separation. It predicts one
stream of discrete units per speaker in the mixture, at several temporal
resolutions.

![SepRQ architecture](https://raw.githubusercontent.com/SevKod/SepRQ/main/assets/seprq_architecture.png)

*Fig. 1. SepRQ performs pseudo source separation in the discrete space. Random
vector quantizers (RVQs) give speaker-specific discrete labels at several
resolutions.*

- **Pseudo source separation:** each separation head predicts the frozen
  BEST-RQ codewords of one clean speaker from the mixture. Utterance-level PIT
  resolves speaker order.
- **Mask-free:** masking can hide exactly the content needed to disentangle a
  mixture. SepRQ predicts units over the full utterance, which uses every frame
  for training.
- **Multi-resolution:** a separation objective follows every two Conformer
  layers, with frame folding going from 20 ms to 320 ms and one codebook per
  scale.

<a id="results"></a>

## 👥 Results

Frozen upstreams with SUPERB / TS-SUPERB downstream heads.

### Multi-speaker SUPERB

Speaker diarization (SD), speech separation (SS) and speech enhancement (SE).
LS = LibriSpeech, LL = Libri-Light, Mix = LL-60k + GigaSpeech-10k + VoxPopuli-24k.

<table>
  <thead>
    <tr>
      <th rowspan="2">Model</th>
      <th rowspan="2">Class</th>
      <th rowspan="2">#Param (M)</th>
      <th rowspan="2">Data (h)</th>
      <th>SD</th>
      <th>SS</th>
      <th colspan="2">SE</th>
    </tr>
    <tr>
      <th>DER ↓</th>
      <th>SI-SDRi ↑</th>
      <th>PESQ ↑</th>
      <th>STOI ↑</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="8"><i>Generic SSLs</i></td></tr>
    <tr><td>HuBERT Base</td><td>Base</td><td>94.68</td><td>LS-960</td><td>5.88</td><td>9.36</td><td>2.58</td><td>93.9</td></tr>
    <tr><td>WavLM Base</td><td>Base</td><td>94.70</td><td>LS-960</td><td>4.55</td><td>10.37</td><td>2.58</td><td>94.0</td></tr>
    <tr><td>WavLM Base+</td><td>Base</td><td>94.70</td><td>Mix-94k</td><td>3.50</td><td>10.85</td><td>2.63</td><td>94.3</td></tr>
    <tr><td>HuBERT Large</td><td>Large</td><td>316.62</td><td>LL-60k</td><td>5.75</td><td>10.45</td><td>2.64</td><td>94.2</td></tr>
    <tr><td>WavLM Large</td><td>Large</td><td>316.62</td><td>Mix-94k</td><td>3.24</td><td>11.19</td><td>2.70</td><td>94.5</td></tr>
    <tr><td colspan="8"><i>Cocktail-party SSLs</i></td></tr>
    <tr><td>C-HuBERT Base</td><td>Base</td><td>96.00</td><td>LS-960</td><td>2.77</td><td>11.08</td><td>2.63</td><td>94.0</td></tr>
    <tr><td>C-HuBERT Large</td><td>Large</td><td>318.00</td><td>LL-60k</td><td>2.65</td><td>11.24</td><td>2.65</td><td>94.3</td></tr>
    <tr><td colspan="8"></td></tr>
    <tr><td><b>⭐ SepRQ ⭐</b></td><td><b>Base</b></td><td><b>85.68</b></td><td><b>LS-960</b></td><td><b>2.08</b></td><td><b>12.10</b></td><td><b>2.67</b></td><td><b>94.4</b></td></tr>
  </tbody>
</table>

### TS-SUPERB

Target speaker extraction (TSE), personalized speech extraction (PSE),
personalized VAD (PVAD), target-speaker ASR (TS-ASR).

<table>
  <thead>
    <tr>
      <th rowspan="3">Upstream</th>
      <th rowspan="3">#Param (M)</th>
      <th colspan="2">TSE</th>
      <th colspan="2">PSE</th>
      <th rowspan="3">PVAD<br>mAP ↑</th>
      <th colspan="2">TS-ASR</th>
    </tr>
    <tr>
      <th rowspan="2">SI-SDRi ↑</th>
      <th rowspan="2">STOI ↑</th>
      <th rowspan="2">SI-SDRi ↑</th>
      <th rowspan="2">STOI ↑</th>
      <th colspan="2">WER ↓</th>
    </tr>
    <tr>
      <th style="white-space: nowrap;">(w/o LM)</th>
      <th style="white-space: nowrap;">(w/ LM)</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>HuBERT Base</td><td>94.68</td><td>9.64</td><td>87.30</td><td>8.61</td><td>79.92</td><td>94.60</td><td>36.86</td><td>30.52</td></tr>
    <tr><td>WavLM Base</td><td>94.70</td><td>10.26</td><td>88.40</td><td>9.65</td><td>81.57</td><td>94.40</td><td>27.82</td><td>22.68</td></tr>
    <tr><td>WavLM Base+</td><td>94.70</td><td>10.69</td><td>89.00</td><td>10.01</td><td>82.67</td><td>95.00</td><td>24.75</td><td>20.06</td></tr>
    <tr><td><b>⭐ SepRQ ⭐</b></td><td><b>85.68</b></td><td><b>12.53</b></td><td><b>91.45</b></td><td><b>11.18</b></td><td><b>85.60</b></td><td><b>96.61</b></td><td><b>22.26</b></td><td><b>16.78</b></td></tr>
  </tbody>
</table>

### Out-of-domain

EEND diarization on DIHARD 3 and ConvTasNet separation on WSJ0-2/3mix.

<table>
  <thead>
    <tr>
      <th rowspan="3">Upstream</th>
      <th colspan="2">Diarization</th>
      <th colspan="2">Separation</th>
    </tr>
    <tr>
      <th colspan="2">DIHARD 3</th>
      <th>WSJ0-2mix</th>
      <th>WSJ0-3mix</th>
    </tr>
    <tr>
      <th>FA / MD / SC ↓</th>
      <th>DER ↓</th>
      <th>SDRi ↑</th>
      <th>SDRi ↑</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>w/o SSL features</td><td>6.1 / 8.1 / 4.9</td><td>19.3</td><td>16.4</td><td>13.1</td></tr>
    <tr><td>HuBERT Base</td><td>4.3 / 8.6 / 4.7</td><td>17.7</td><td>17.0</td><td>12.7</td></tr>
    <tr><td>WavLM Base</td><td>4.4 / 8.3 / 4.5</td><td>17.3</td><td>17.5</td><td>13.2</td></tr>
    <tr><td>WavLM Base+</td><td>4.8 / 7.6 / 4.2</td><td>16.6</td><td>18.2</td><td>13.4</td></tr>
    <tr><td><b>⭐ SepRQ (2 src) ⭐</b></td><td><b>4.9 / 7.4 / 3.8</b></td><td><b>16.1</b></td><td><b>19.8</b></td><td><b>14.5</b></td></tr>
    <tr><td><b>⭐ SepRQ (3 src) ⭐</b></td><td><b>5.0 / 7.3 / 4.1</b></td><td><b>16.4</b></td><td><b>19.4</b></td><td><b>17.2</b></td></tr>
  </tbody>
</table>

## Run a task

Install the SepRQ package to use the downstream pipelines.

```bash
pip install seprq
```

See the [downstream model card](https://huggingface.co/SepRQ/seprq-downstream) for the shared checkpoint repository and its task list.

Run a task in three steps:

1. **Choose an upstream** from the [available models](#available-models).
2. **Choose a downstream task** from the [task overview](#task-overview).
3. **Run the pipeline** with the corresponding example below (or **your own audio**).

Downstream heads are published for `SepRQ` (`streams=2`, and `streams=3` on DIHARD 3
and WSJ0-mix), `HuBERT_BASE`, `WavLM_BASE`, and `WavLM_BASE_PLUS`.

**Note:** Extraction tasks require a speaker enrollment utterance.

### Task overview

| ID | Task name | Dataset | Enrollment |
|---|---|---|---|
| [SS](#speech-separation) | Speech separation | Libri2Mix | No |
| [SD](#speaker-diarization) | Speaker diarization | Libri2Mix | No |
| [SE](#speech-enhancement) | Speech enhancement | VoiceBank-DEMAND | No |
| [TSE](#target-speaker-extraction) | Target-speaker extraction | Libri2Mix | Yes |
| [PSE](#personalized-speech-extraction) | Personalized speech extraction | SparseLibriMix | Yes |
| [PVAD](#personalized-vad) | Personalized VAD | SparseLibriMix | Yes |
| [TS-ASR](#target-speaker-asr) | Target-speaker ASR | Libri2Mix | Yes |
| [DH3](#speaker-diarization-dihard-3) | Speaker Diarization (DIHARD 3) | DIHARD 3 | No |
| [WSJ2](#speech-separation-wsj0-2mix) | Speech Separation (WSJ0-2mix) | WSJ0-2mix | No |
| [WSJ3](#speech-separation-wsj0-3mix) | Speech Separation (WSJ0-3mix) | WSJ0-3mix | No |

#### Speech separation

```python
from seprq import SepRQPipeline

pipe = SepRQPipeline("separation", upstream="SepRQ", streams=2)

# Input mixture - [num_samples]
mixture = "hf.co/SepRQ/SepRQ/blob/main/ex/SS/mix1.wav"

save_to = "./output"

sources = pipe(mixture, save_to=save_to)
# [num_speakers, num_samples]

# ./output/source1.wav
# ./output/source2.wav
```

#### Speaker diarization

```python
from seprq import SepRQPipeline

pipe = SepRQPipeline("diarization", upstream="SepRQ", streams=2)

# Input mixture - [num_samples]
mixture = "hf.co/SepRQ/SepRQ/blob/main/ex/SD/mix1.wav"

save_to = "./output"

activations = pipe(mixture, save_to=save_to)
# [time, num_speakers]

# ./output/activations.rttm
```

#### Speech enhancement

```python
from seprq import SepRQPipeline

pipe = SepRQPipeline("enhancement", upstream="SepRQ", streams=2)

# Input mixture - [num_samples]
mixture = "hf.co/SepRQ/SepRQ/blob/main/ex/SE/mix1.wav"

save_to = "./output"

clean = pipe(mixture, save_to=save_to)
# [num_samples]

# ./output/cleaned.wav
```

#### Target-speaker extraction

```python
from seprq import SepRQPipeline

pipe = SepRQPipeline("target-speaker-extraction",
                     upstream="SepRQ",
                     streams=2)

# Input mixture - [num_samples]
mixture = "hf.co/SepRQ/SepRQ/blob/main/ex/TSE/mix1.wav"
enrollment = "hf.co/SepRQ/SepRQ/blob/main/ex/TSE/enroll1.wav"

save_to = "./output"

target = pipe(mixture, enrollment=enrollment, save_to=save_to)
# [num_samples]

# ./output/extracted_audio.wav
```

#### Personalized speech extraction

```python
from seprq import SepRQPipeline

pipe = SepRQPipeline("personalized-extraction",
                     upstream="SepRQ",
                     streams=2)

# Input mixture - [num_samples]
mixture = "hf.co/SepRQ/SepRQ/blob/main/ex/PSE/mix1.wav"
enrollment = "hf.co/SepRQ/SepRQ/blob/main/ex/PSE/enroll1.wav"

save_to = "./output"

target = pipe(mixture, enrollment=enrollment, save_to=save_to)
# [num_samples]

# ./output/extracted_audio.wav
```

#### Personalized VAD

```python
from seprq import SepRQPipeline

pipe = SepRQPipeline("personalized-vad", upstream="SepRQ", streams=2)

# Input mixture - [num_samples]
mixture = "hf.co/SepRQ/SepRQ/blob/main/ex/PVAD/mix1.wav"
enrollment = "hf.co/SepRQ/SepRQ/blob/main/ex/PVAD/enroll1.wav"

save_to = "./output"

activations = pipe(mixture, enrollment=enrollment, save_to=save_to)
# [time]

# ./output/activations.rttm
```

#### Target-speaker ASR

```python
from seprq import SepRQPipeline

pipe = SepRQPipeline("target-speaker-asr",
                     upstream="SepRQ",
                     streams=2)

# Input mixture - [num_samples]
mixture = "hf.co/SepRQ/SepRQ/blob/main/ex/TS-ASR/mix1.wav"
enrollment = "hf.co/SepRQ/SepRQ/blob/main/ex/TS-ASR/enroll1.wav"

save_to = "./output"

text = pipe(mixture, enrollment=enrollment, save_to=save_to)

# ./output/extracted_transcript.txt
```

#### Speaker Diarization (DIHARD 3)

```python
from seprq import SepRQPipeline

pipe = SepRQPipeline("diarization-dihard3",
                     upstream="SepRQ",
                     streams=2)

# Input mixture - [num_samples]
mixture = "hf.co/SepRQ/SepRQ/blob/main/ex/DH3/mix1.wav"

save_to = "./output"

activations = pipe(mixture, save_to=save_to)
# [time, num_speakers]

# ./output/activations.rttm
# Local segmentation only (EEND).
# Not intended for long file recordings without clustering.
```

#### Speech Separation (WSJ0-2mix)

```python
from seprq import SepRQPipeline

pipe = SepRQPipeline("separation-wsj0-2mix",
                     upstream="SepRQ",
                     streams=2)

# Input mixture - [num_samples]
mixture = "hf.co/SepRQ/SepRQ/blob/main/ex/WSJ2/mix1.wav"

save_to = "./output"

sources = pipe(mixture, save_to=save_to)
# [num_speakers, num_samples]

# ./output/source1.wav
# ./output/source2.wav
```

#### Speech Separation (WSJ0-3mix)

```python
from seprq import SepRQPipeline

pipe = SepRQPipeline("separation-wsj0-3mix",
                     upstream="SepRQ",
                     streams=3)

# Input mixture - [num_samples]
mixture = "hf.co/SepRQ/SepRQ/blob/main/ex/WSJ3/mix1.wav"

save_to = "./output"

sources = pipe(mixture, save_to=save_to)
# [num_speakers, num_samples]

# ./output/source1.wav
# ./output/source2.wav
# ./output/source3.wav
```

## Citation

If SepRQ helps your research, please cite the paper: [arXiv:2610.04690](https://arxiv.org/abs/2610.04690).

```bibtex
@misc{baroudi2026seprqselfsupervisedspeech,
  title         = {SepRQ : Self-Supervised Speech Mixture Representation Learning
                   via Mask-Free, Multi-Scale Source Separation},
  author        = {Séverin Baroudi and Hervé Bredin and Ricard Marxer},
  year          = {2026},
  eprint        = {2610.04690},
  archivePrefix = {arXiv},
  primaryClass  = {eess.AS},
  url           = {https://arxiv.org/abs/2610.04690}
}
```

## Acknowledgments

This work was granted access to the HPC resources of IDRIS under the allocations AD011014044R2, 2024-AD011015163 and AD011016519 made by GENCI, and supported by the Agence de l'Innovation Défense under the grant number 2022 65 0079. It also benefited from the support of the French National Research Agency through the ANR-20-CE23-0012-01 (MIM) grant.
