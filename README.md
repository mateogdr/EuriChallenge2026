# Rehab Monitor: real-time rehabilitation exercise tracking

Solution by Team **Azul Claro** (a team of three) for **EURIChallenge 2026**, a 48-hour hackathon organised by Eurielec and EESTEC LC Madrid at ETSIT, Universidad Politécnica de Madrid (13–15 November 2026).

The challenge: guide and evaluate physical rehabilitation exercises in real time using only a webcam and MediaPipe Pose. The organisers provided the base infrastructure (camera, pose estimation and a Streamlit interface, all in Docker). Our work is the exercise logic in [`app/rehab_engine.py`](app/rehab_engine.py), which is scored automatically by running [`eval.py`](eval.py) on test videos.

**Team:** Mateo Garrido del Río and two teammates, all third-year Data Systems Engineering students at ETSIT-UPM.

## What the engine does

All timing uses the video timestamps, never frame counts, so results do not depend on FPS or processing speed. Landmarks are converted to pixels so angles are not distorted by landscape or portrait videos.

### Phase 1: shoulder abduction counter
The starting code used a 2D hip–shoulder–wrist angle and could not tell a lateral raise (abduction) from a forward raise (flexion). A repetition now needs three checks at once, held for 0.3 s:

| Check | Joints | Threshold |
|---|---|---|
| Straight elbow | wrist–elbow–shoulder | ≥ 135° |
| Arm raised | hip–shoulder–elbow | > 80° |
| Arm in the lateral plane | elbow depth (z) vs. full arm length | ≤ 30° out of plane |

The repetition is counted when the arm comes back down below 35°, so only complete repetitions count. MediaPipe's z coordinate is noisy, so the out-of-plane angle has its own exponential filter.

### Phase 2: squat counter
Seen from the front, the knee angle barely changes during a squat, because the knee moves towards the camera. The starting code counted 0 front-facing squats in our tests. We combine two measures:

- **Side view:** 2D knee angle, down below 100° and up above 160°.
- **Front view:** the thigh points at the camera and looks shorter on screen. We use the ratio between the vertical length of the thigh and of the shin: down below 0.85, up above 0.90.
- **Kick filter:** the two ankles must be at a similar height (difference below half a shin length), so lifting one leg does not count as a squat.
- **Timing:** at least 0.5 s in the down position (hysteresis against oscillation near the threshold), and repetitions held longer than 4 s are discarded (for example, sitting down).

### Phase 3: compensation detection
Detects sustained lateral trunk lean (hip midpoint → shoulder midpoint versus vertical):

- Exponential (EMA) filter against MediaPipe jitter.
- Hysteresis: a compensation starts above 15° and ends below 10°.
- It must last 0.3 s, and the timestamp stored is the moment it started, with at least 1 s between errors.
- Only measured when the person faces the camera; in profile, leaning forward would look like a lateral lean.

### Extra: Stream Deck
We programmed an Elgato Stream Deck key to type the rebuild command (`docker compose up --build`) in the terminal: one press to rebuild and test.

## Results

Simulated movements (synthetic landmarks), starting code vs. ours:

| Test | Expected | Starting code | Ours |
|---|---|---|---|
| 6 lateral abductions (90° and 160°) | 6 | 6 | 6 |
| 6 raises with the elbow bent 70° | 0 | 6 | 0 |
| 6 forward raises (flexion) | 0 | 6 | 0 |
| 6 front-facing squats | 6 | 0 | 6 |
| 2 trunk leans of 25° for 1 s | 2 | 0 | 2 |

On our own 2-minute test video, the engine counted 9 abductions, 10 squats and 2 compensations (at 15.23 s and 18.77 s).

## Known limitations
- The front-view threshold (thigh/shin ratio 0.85) also accepts shallow squats.
- If MediaPipe loses the pose for a single frame at the bottom of a fast squat, that repetition can be lost.
- Shoulder-shrug compensation constants are defined but not implemented.

## How to run

Requirements: Git, Docker with Docker Compose and a modern browser.

```bash
docker compose up --build          # interface at http://localhost:8501
```

Automatic evaluation on a video (writes `resultados.json`):

```bash
docker compose run --rm -v "$PWD":/proyecto -w /proyecto web python eval.py /proyecto/video.mp4
```

Output schema:

```json
{
  "fase_1": { "repeticiones_abduccion": 0 },
  "fase_2": { "repeticiones_sentadilla": 0 },
  "fase_3": { "compensaciones_detectadas": false, "timestamps_errores_segundos": [] }
}
```

## Credits
Base repository, interface and challenge by [Eurielec](https://github.com/Eurielec/EuriChallenge2026) and EESTEC LC Madrid, released under the MIT License (see [LICENSE](LICENSE)). Cameras and Stream Deck by Elgato.
