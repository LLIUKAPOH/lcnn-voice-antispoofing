<picture>
  <source media="(max-width: 640px)" srcset=".github/assets/voice-mobile.svg">
  <img src=".github/assets/voice.svg" alt="STC-LCNN voice anti-spoofing on ASVspoof 2019 LA. The waveform and log-power spectrogram show the same synthetic signal over 4.97 seconds.">
</picture>

# Detecting synthetic and converted speech

**STC-LCNN** is a light convolutional network that distinguishes genuine speech from synthesized or voice-converted speech. This PyTorch implementation produces one score per recording on [ASVspoof 2019 Logical Access](https://doi.org/10.7488/ds/2555). Higher scores favor genuine speech.

[Dev results](#development-results) · [How it works](#how-it-works) · [Evaluate a checkpoint](#evaluate-a-checkpoint) · [Training](#training) · [Model code](src/model/lcnn.py) · [Paper](https://www.isca-archive.org/interspeech_2019/lavrentyeva19_interspeech.html)

## Development results

We selected the checkpoint on the [ASVspoof 2019 LA development split](src/configs/datasets/train.yaml) (`dev`). These scores describe that split only. The training log contains no scores for the held-out `eval` split.

| Epoch | EER ↓ | Accuracy ↑ |
|:---|---:|---:|
| 1 · First | 2.7550% | 84.87% |
| **29 · Selected** | **0.0000%** | **100.00%** |
| 30 · Final | 0.1172% | 97.62% |

EER first reached zero at epoch 9. The [trainer](src/trainer/base_trainer.py) updates `model_best.pth` on ties, so epoch 29 was the last checkpoint to match that minimum.

[All 30 epochs (CSV)](.github/assets/dev-metrics.csv) · Comet ML run `stc-lcnn-fft1724-b32-crop-softweights` · July 2026

## How it works

The orange waveform above tracks amplitude over time. The bright bands in the spectrogram show which frequencies carry the most energy at each instant. Both views use the same synthetic example.

1. **Audio** · The [dataset loader](src/datasets/asvspoof.py) reads FLAC files, mixes channels to mono and resamples to 16 kHz when needed.
2. **Spectrogram** · The [log-power STFT](src/transforms/stft.py) uses a 1,724-sample Blackman window and a 130-sample hop. Each recording becomes **863 frequency bins × 600 frames**. Training crops long inputs at random. Evaluation takes the first 600 frames. Short inputs repeat to fill the window.
3. **Classification** · Nine convolutional layers with Max-Feature-Map and four pooling stages produce a `32 × 53 × 37` feature tensor. The [LCNN](src/model/lcnn.py) reduces it to an 80-dimensional embedding and returns two logits.

### Max-Feature-Map in one example

At each time–frequency position, two channels compete. The larger value survives. In the bottom-right cell of this example, **−1 wins over −3**. The operation halves the number of channels while preserving the grid.

![Two example feature maps and their elementwise maximum. The first row of the output is 5, 7, 6 and the second is 4, 8, −1.](.github/assets/max-feature-map.svg)

### Reading the score

The [classifier score](src/trainer/inferencer.py) is the difference between two logits, `bona_fide − spoof`. A positive value favors genuine speech, a negative value favors a spoof, and zero means a tie.

**Accuracy** is the [mean of batch accuracies](src/metrics/tracker.py) using the larger logit to predict each label. **Equal error rate (EER)** varies the threshold to find where the rate of accepting spoofs comes closest to the rate of rejecting genuine recordings. The [implementation](src/metrics/classification.py) reports the average of those two rates as a percentage. Lower EER is better.

## Evaluate a checkpoint

You need the **Logical Access (LA)** portion of [ASVspoof 2019](https://datashare.ed.ac.uk/items/31074a11-b6f6-4e92-a4ad-07093f8c0c45) and a compatible, trusted LCNN checkpoint. Both are external to this repository. The inference script reads a labeled partition and writes one score per utterance.

From the repository root, install the [dependencies](requirements.txt) in a virtual environment. Set `LA` to the directory containing `ASVspoof2019_LA_cm_protocols/` and `ASVspoof2019_LA_eval/flac/`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

LA=/path/to/LA
python inference.py \
  datasets.val.root_dir="$LA" \
  inferencer.from_pretrained=/path/to/model_best.pth \
  inferencer.save_dir=outputs/eval \
  inferencer.output_file=scores.csv
```

The command writes `utterance_id` and `score` to `outputs/eval/scores.csv` without a header row. The [eval partition](src/configs/datasets/eval.yaml) uses the loader name `val`, so [inference](inference.py) prints `val_accuracy` and `val_EER`.

## Training

<details>
<summary><strong>Train from scratch and select a checkpoint</strong></summary>

Use the same environment and `LA` path as above, with the `train` and `dev` partitions extracted. The [logger](src/logger/comet.py) uses Comet and calls `comet_ml.login()` at startup. Configure credentials locally before training.

```bash
python train.py \
  datasets.train.root_dir="$LA" \
  datasets.val.root_dir="$LA" \
  writer.run_name=lcnn-la-01 \
  trainer.override=false
```

Keep `trainer.override=false` to protect previous checkpoints. A fresh run with the default `true` [deletes the existing directory](src/utils/init_utils.py) if the name is reused.

| Setting | Training configuration |
|---|---|
| Data | Fit on `train`, select the lowest EER on `dev`, evaluate separately on `eval` |
| Schedule | 30 epochs, batch size 32, seed 1 |
| Optimizer | Adam, learning rate 0.0003, weight decay 0.0001 |
| Loss | Weighted cross-entropy with class weights 0.83 for spoof and 2.48 for bona fide, label smoothing 0.05 |
| Classifier | Dropout 0.75 before the final batch normalization |

Use `saved/lcnn-la-01/model_best.pth` as the checkpoint in the evaluation command above.

[Training config](src/configs/train.yaml) · [Data loader](src/configs/dataloader/audio.yaml) · [STFT](src/configs/transforms/batch_transforms/stft.yaml) · [LCNN](src/configs/model/lcnn.yaml)

</details>

## Credits

The model follows the LCNN architecture in [Lavrentyeva et al., *STC Antispoofing Systems for the ASVspoof2019 Challenge*](https://www.isca-archive.org/interspeech_2019/lavrentyeva19_interspeech.html). This implementation uses [weighted cross-entropy](src/loss/cross_entropy.py).

The training framework builds on Petr Grinberg’s [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template). See the [template citation](CITATION.cff) and [MIT license](LICENSE).
