# tt-scout

[![tests](https://github.com/Pai-88/tt-scout/actions/workflows/tests.yml/badge.svg)](https://github.com/Pai-88/tt-scout/actions/workflows/tests.yml)

Table tennis match analysis from a single phone video: points, winners, 3D shot speeds and player posture, run offline.

<p align="center">
  <img src="docs/media/own/point.gif" width="820" alt="One analysed point: skeletons, ball trail, score and shot speed">
</p>

**[Example report](https://paingheinhtet.com/tt-scout/report.html)** with a clip of every point.

## At a glance

| | |
|:--|:--|
| Input | One phone on a tripod at the side of the table, 60 fps |
| Calibration | From the table itself (2.74 x 1.525 m); corners found automatically on 8 of 8 own recordings and 12 of 12 OpenTTGames clips |
| Points and winners | Correct on all 21 point endings judged by eye across two recordings (one used to tune the rules) |
| Shot speed | 3D flight fit with gravity, drag and spin; each shot has its own error bar (typically 4 to 5%) |
| Learned detector | BallNet U-Net, 1.56M parameters; ball found in 98% of frames vs 77% classical on held-out OpenTTGames clips |
| Output | Per-match report with clips, stats, placement and momentum; a profile page per player |
| Privacy | Runs locally; nothing is uploaded |

## Status

Working research prototype (v0.3.0); speed accuracy is validated in simulation but not yet on a real ball, and the
point rules can't tell an edge ball from a near miss.

## How it works

- **Calibration:** the four table corners give camera pose and focal length via OpenCV `solvePnP` (`tablefind.py`).
- **Ball tracking:** background subtraction and a constant-velocity tracker (`detector.py`, `tracker.py`), with an optional learned detector.
- **Points:** bounces, hits and net crossings from kinks in the ball path feed a state machine for score, server and winner (`events.py`, `points_v1.py`, `scoring.py`).
- **Speed:** each shot is fitted in 3D with Levenberg-Marquardt, anchored at the bounce on the table (`flight.py`).
- **Bodies:** Apple Vision 2D and 3D skeletons (macOS only) give stance, trunk lean, shoulder turn and knee bend, compared with professionals on OpenTTGames.

<details>
<summary>More figures: calibration, 3D flights, posture, report pages</summary>

<img src="docs/media/table_calibration.jpg" width="560" alt="Table edges found automatically">

<img src="docs/media/own/ball_flight_3d.jpg" width="760" alt="One player's shots rebuilt in 3D">

<table>
  <tr>
    <td width="50%"><img src="docs/media/own/posture_at_contact.jpg" alt="Posture at contact"><br><sub>Posture at contact.</sub></td>
    <td width="50%"><img src="docs/media/own/forehand_3d.gif" alt="Forehand in 3D against a professional"><br><sub>Forehand in 3D (orange) against a professional (grey).</sub></td>
  </tr>
  <tr>
    <td><img src="docs/media/own/foot_position.jpg" alt="Foot position at contact"><br><sub>Foot position at contact.</sub></td>
    <td><img src="docs/media/own/strike_timing.jpg" alt="Strike timing on the bounce"><br><sub>Strike timing on the bounce.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/media/own/live_frame.jpg" alt="Clip frame"><br><sub>A clip as it plays.</sub></td>
    <td><img src="docs/media/own/report_stats.jpg" alt="Match stats"><br><sub>Match stats.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/media/own/report_placement.jpg" alt="Shot placement"><br><sub>Placement of serves, third balls and returns.</sub></td>
    <td><img src="docs/media/own/report_momentum_rallies.jpg" alt="Momentum and rally lengths"><br><sub>Momentum and rally lengths.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/media/own/hero_cards.jpg" alt="Player cards"><br><sub>Player cards; every bar is a measured number.</sub></td>
    <td><img src="docs/media/own/player_profile.jpg" alt="Player profile"><br><sub>Player profile across recordings.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/media/own/comic_panel.jpg" alt="End-of-point panel"><br><sub>Panel shown when a point ends.</sub></td>
    <td><img src="docs/media/report.png" alt="Match report"><br><sub>Match report.</sub></td>
  </tr>
</table>

<img src="docs/media/rally.gif" width="640" alt="Rally from professional footage">

</details>

## Repository layout

| Path | Contents |
|:--|:--|
| `tt_scout/` | Package: calibration, tracking, events, 3D flight, bodies, clips, report, web app |
| `tt_scout/ml/` | Learned ball detector: model, training, physics-confirmed labels, inference |
| `tools/` | Swift programs for skeletons via Apple Vision |
| `scripts/` | `new_match.py` (phone file to report) and helpers |
| `analysis/` | Checks and figures behind the reported numbers |
| `synth/` | Synthetic matches with known ball physics |
| `tests/` | Test suite |
| `data/`, `labels/`, `results/` | OpenTTGames calibrations, truth and metrics (see `DATA_LICENSE.md`) |

## Getting started

Requires Python 3.10+ and ffmpeg. Skeletons need macOS with Xcode command line tools.

```bash
git clone https://github.com/Pai-88/tt-scout
cd tt-scout
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

tt-scout serve                                             # local upload page
python scripts/new_match.py IMG_1234.MOV --near Alex --far Sam   # full pipeline from the command line
tt-scout analyse match.mp4                                 # quicker path, no skeletons
tt-scout calibrate match.mp4                               # click corners if auto-detection fails

python -m unittest discover -s tests -t .                  # tests, no footage needed
```

`--near` is the player at the left of the picture.

<details>
<summary>Filming guidelines</summary>

Place the phone at the side of the table, level with the net, with the whole table and both players in view, fixed for
the whole match, at 60 fps. Recordings made from past the end of the table are refused before tracking, because the near
player hides the ball at every hit (`tt_scout/filming.py`).

</details>

<details>
<summary>Accuracy and limitations</summary>

| What | Result | Evidence |
|:--|:--|:--|
| Winner of each point | Correct on all 21 point endings that could be judged by eye in two recordings: 16 of 16 on one (rules tuned on it, so a best case) and 5 of 5 checked blind on the other | Frame-by-frame hand check (recordings not included) |
| Shot speed | Per-shot error bar, typically 4 to 5% on own recordings; median error 3% on simulated shots with noise, spin and hidden racket contacts | `analysis/speed_accuracy.py` |
| Speed on a real ball | Not measured yet. `tt-scout droptest` compares drops from a measured height with physics (4.15 m/s from 1.00 m) | `tt_scout/droptest.py` |
| Table corners | 8 of 8 side-on recordings, every corner within 1.3 px of the hand fit; 12 of 12 OpenTTGames clips | `analysis/check_autocal.py` |
| Ball, points, winners (professional footage) | See figure below | 7 held-out OpenTTGames clips |
| Learned detector on phone footage | 95 to 98% of physics-confirmed ball positions in an unseen hall | `analysis/phone_ml_eval.py` |

![Classical versus learned ball detector on 7 held-out OpenTTGames clips](out_ml/results_all7.png)

Limitations:
- Motion towards or away from the camera is the least well observed. A speed whose racket contact was hidden is carried back from the bounce and marked approximate (~).
- The rules can't tell a ball that clips the table edge from one that just misses.
- A second game in view is filtered out, but points from those stretches are less reliable.
- Filming from behind a player is refused.

A speed is only counted when the hit was seen, and a clip only shows an ending it saw: the ball reaching the floor, the
net, or a second bounce.

</details>

<details>
<summary>Learned ball detector (BallNet)</summary>

`tt_scout/ml/` holds BallNet, a U-Net with 1.56 million parameters that takes three frames and predicts a ball heatmap.

**Professional footage.** Trained on the OpenTTGames training matches, it finds the ball in 98% of labelled frames on the
seven held-out clips (classical: 77%) and lifts point F1 from 0.81 to 0.92 with the rest of the pipeline unchanged.

<img src="docs/media/detector_comparison.gif" width="760" alt="Classical and learned detectors side by side">

<sub>Left: classical. Right: BallNet. OpenTTGames test_4, slowed 4x.</sub>

**Phone footage, no hand labelling.** `tt_scout/ml/pseudo.py` turns an analysed recording into training data. A tracker
position becomes a label only where the 3D fit confirms it (within 5 px of the fitted flight, or on a smooth path from a
bounce to the next hit); dead time between points gives ball-free frames. Eight recordings gave about 32,000 labels.
Labels taken from the fitted flight alone, in frames the tracker missed, were checked by eye and dropped: most were tens of
pixels off.

Trained on five recordings from one hall, epoch and threshold chosen on a sixth, tested on two recordings from another hall
on another day:

**Short match, 21 points**

| Ball found by | Labelled balls found | Shots with speed | Hand-checked endings |
|:--|:-:|:-:|:-:|
| Classical tracker | | 86 | 16 of 16 |
| Tracker + network (own recordings only) | 98.1% | 93 | 16 of 16 |
| Tracker + OpenTTGames weights, fine-tuned | 98.9% | 92 | 16 of 16 |
| Tracker + OpenTTGames weights as is | 99.4% | 91 | 15 of 16 |

**Long match, 87 points**

| Ball found by | Labelled balls found | Shots with speed | Hand-checked endings |
|:--|:-:|:-:|:-:|
| Classical tracker | | 388 | 5 of 6 |
| Tracker + network (own recordings only) | 95.1% | 443 | 4 of 6 |
| Tracker + OpenTTGames weights, fine-tuned | 96.1% | 449 | 5 of 6 |
| Tracker + OpenTTGames weights as is | 96.8% | 509 | 5 of 6 |

Network rows use `--detector both`. "Labelled balls found" measures agreement with physics-confirmed tracker labels, not
truth; where they disagree, frames checked by eye mostly favour the network (the tracker sits on an arm, hip or shoe). The
point rules were tuned on the classical tracker, which goes quiet when a point ends, while the network keeps seeing the
ball, and on the longer match this moved some endings. Reports therefore default to the classical tracker; the learned
detector is opt-in (`--detector learned` or `both`).

<table>
  <tr>
    <td width="50%"><img src="docs/media/own/network_heatmap.jpg" alt="Network heatmaps over a 61-shot rally"><br><sub>Every ball found in a 61-shot rally, in an unseen hall.</sub></td>
    <td width="50%"><img src="docs/media/own/training_curves_phone.jpg" alt="Training loss and validation F1"><br><sub>Training loss, and F1 and recall on the held-back recording.</sub></td>
  </tr>
</table>

No weights are included. Weights trained on, or started from, the OpenTTGames labels are research-only (see
`DATA_LICENSE.md`); weights trained from scratch on your own recordings carry no such restriction.

```bash
pip install -e ".[ml]"
python -m tt_scout.ml.pseudo out/match_a --video match_a.mp4 --table match_a_table.json --pose match_a_pose.csv --game phone_a
python -m tt_scout.ml.train --train phone_a phone_b --val phone_c --fps 60 --stride 1 --out models/ballnet_phone.pt
python analysis/phone_ml_eval.py out/match_d --video match_d.mp4 --table match_d_table.json --game phone_d --ckpt models/ballnet_phone.pt
tt-scout analyse match.mp4 --detector both --model models/ballnet_phone.pt
```

To train on OpenTTGames instead, download it (below) and run `python -m tt_scout.ml.train`.

</details>

<details>
<summary>Reproducing the numbers</summary>

The first three need no footage. The last two need a clip from [OpenTTGames](https://lab.osai.ai/): save the video as
`data/test_2.mp4` and unzip its markup into `data/test_2_markup/`.

```bash
python -m unittest discover -s tests -t .   # test suite (about 3 minutes)
python synth/check_pipeline.py              # synthetic matches with known physics (about 6 minutes)
python analysis/speed_accuracy.py           # simulated shots through a calibrated camera (about 3 minutes)
python openttgames.py data/test_2           # table + truth for OpenTTGames test_2
python eval_openttgames.py data/test_2      # score the tracker against its labels
```

Other root scripts: `eval_points.py` scores points against labels; `calibrate_table.py`, `label_events.py` and
`label_points.py` are for clicking table corners and labelling events or points by hand.

</details>

## Privacy

Recordings of people are personal data. `.gitignore` keeps footage, reports, profiles and training frames out of git.
Everyone shown in `docs/media/own/` agreed to appear. The upload page only answers requests from the local machine.

## Licence

Code: MIT (`LICENSE`). Files derived from OpenTTGames and Extended OpenTT Games are CC BY-NC-SA 4.0, listed with citations in
`DATA_LICENSE.md`. Images and clips in `docs/media/own/` show real people and are not licensed for reuse.
