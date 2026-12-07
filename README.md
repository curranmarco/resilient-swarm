# resilient-swarm

**A team of drones searching for a moving target keeps working when one of them drops out mid-mission.**

Three drones search a 400 × 400 m area for a person walking at random. Partway through, one drone
is lost (battery death or a comms dropout). The remaining drones have to notice and take over the
lost drone's area; otherwise part of the map silently goes unsearched.

> **Research question:** how much does in-flight task reallocation reduce time-to-detection and
> track loss after a drone failure, compared with a static area partition?

![Static partition vs reassign-on-failure: drone 1 dies at t=450 s](docs/media/week3_failure_demo.gif)

*Same seed, same failure. Left: the static plan never reacts and the middle strip goes stale
(white). Right: the failure is detected from missing heartbeats 2.5 s later and the two survivors
re-split the arena between them. Shading = how recently each cell was seen.*

## How it works

| Piece | What it does |
|---|---|
| `sim2d/` | Lightweight 2D simulator: drone kinematics + battery, random-walk target, sensor with 25 m range and 80% per-step detection, scheduled failure injection (battery / comms). |
| `swarm/failure_detector.py` | Heartbeat-timeout detector: 1 Hz heartbeats, a drone silent for > 3 s is declared lost. The planners only ever learn about failures this way. |
| `swarm/partition.py` | **Static** baseline: one strip per drone, looped lawnmower sweeps, never re-plans. **Reassign-on-failure**: same start; when a drone is declared lost, the arena is re-split among survivors and they are matched to the new strips by optimal assignment on travel distance. |
| `swarm/metrics.py` | Detection times, coverage, *fresh* coverage (share of the area seen in the last 300 s), recovery time after a failure. |
| `experiments/` | Seeded scenario runner, named failure scenarios, comparison script that regenerates every table and figure. |

Algorithms live in `swarm/` and don't import the simulator, so the same code can be wrapped in
ROS 2 nodes for the PX4 SITL + Gazebo stage (in progress).

## Results so far (2D simulator, 20 seeds per row)

![Fresh coverage over time, static vs reassign](docs/media/week3_fresh_coverage.png)

| Failure scenario | Fresh coverage after failure: static | reassign | Recovered: static | reassign |
|---|---|---|---|---|
| one drone lost early (t=150 s) | 79.2% | **99.7%** | 0/20 | 20/20 |
| one drone lost mid-mission (t=450 s) | 85.5% | **99.6%** | 0/20 | 20/20 |
| one drone lost late (t=700 s) | 98.1% | 98.6% | 0/20 | 20/20 |
| two drones lost (t=300 s, 500 s) | 72.0% | **86.5%** | 0/20 | 0/20 |

- With a static plan, losing one of three drones permanently leaves a third of the area unsearched.
  Reallocation recovers full coverage on every seed.
- A late failure barely matters: the lost area doesn't go stale before the mission ends.
- With two drones lost, neither method recovers: one drone needs ~360 s to sweep the whole arena,
  longer than the 300 s freshness window. Reallocation still keeps 14 points more of the map fresh.
- Full table: [`docs/results_week3.md`](docs/results_week3.md). Target tracking (Kalman filter,
  track loss) and an auction-based allocator are next.

## Reproduce

```bash
pip install -e ".[dev]"
pytest -q                                                   # 58 tests
python -m experiments.week3_compare --seeds 20 \
    --gif docs/media/week3_failure_demo.gif                 # table, plot and GIF (~30 s)
python -m experiments.runner --method reassign --scenario mid --seeds 20   # one batch to CSV
```

## Roadmap

- [x] 2D simulator, static baseline, metrics harness
- [x] Failure injection, heartbeat failure detector, reassign-on-failure
- [ ] Kalman-filter target tracker, track-loss metrics, auction-based allocation
- [ ] PX4 SITL + Gazebo + ROS 2 integration (2-3 drones)
- [ ] Full experiment batch and write-up

MIT licence.
