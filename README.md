<p align="center"><img src="assets/banner.svg" width="100%" alt="All About Filters: A small playground of filters for robot localisation"></p>

> *A learning project from 2018, kept for reference and no longer maintained. The work continues in [Kalman Filter for Sensor Fusion](https://github.com/sharathsrini/Kalman-Filter-for-Sensor-Fusion).*

<p align="center"><a href="https://github.com/sharathsrini/All-About-Filters/actions/workflows/run.yml"><img src="https://github.com/sharathsrini/All-About-Filters/actions/workflows/run.yml/badge.svg" alt="Run the EKF"></a></p>

A place to try localisation filters side by side in plain Python, with a simulated robot so you can see the effect of each choice.

### What is here

[`EKF.py`](EKF.py) simulates a robot driving a gentle curve for 50 seconds at 10 Hz. Its odometry (speed and yaw rate) is noisy, and so are its position fixes. An Extended Kalman Filter fuses the two and plots three tracks as it goes: the true path, dead reckoning from odometry alone, and the EKF estimate, plus the covariance ellipse around the estimate.

```mermaid
flowchart LR
    U["Odometry<br/>v, yaw rate"] --> P["Predict<br/>motion model + Jacobian"]
    Z["Position fix<br/>x, y"] --> C["Correct<br/>Kalman gain"]
    P --> C --> E(["Estimate + covariance ellipse"])
    U --> D(["Dead reckoning only"])
```

| Setting | Value in the script |
|---|---|
| Process noise Q | 0.1 m, 0.1 m, 1°, 1 m/s |
| Measurement noise R | 1 m, 40° |
| Time step | 0.1 s |

Change `Q` and `R` and rerun to see the estimate swing between trusting the motion and trusting the fixes.

### Latest run

<table>
<tr><td width="80%" align="center"><img src="results/ekf_localisation.png" width="100%" alt="EKF estimate against the true path, noisy GPS and dead reckoning"><br><sub>EKF estimate (red) against the true path (blue), noisy GPS (green) and dead reckoning (grey)</sub></td></tr>
</table>

Every push runs [`EKF.py`](EKF.py) headless with a fixed random seed through [`ci/run.py`](ci/run.py) in GitHub Actions. The run fails if the filter does not beat both raw GPS and dead reckoning. Latest numbers: [`results/summary.md`](results/summary.md).

### Run it

```bash
pip install numpy matplotlib
python EKF.py          # live animation
python ci/run.py       # headless run, saves results/
```

### Related

[Kalman Filter for Sensor Fusion](https://github.com/sharathsrini/Kalman-Filter-for-Sensor-Fusion) explains the linear filter step by step; [Particle Filter](https://github.com/sharathsrini/Particle-Filter) and [Extended Kalman Filter](https://github.com/sharathsrini/Extended-Kalman-Filter-for-Sensor-Fusion) are the C++ versions.

### Credits

`EKF.py` follows the extended Kalman filter example in [PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics) by Atsushi Sakai and contributors, with the same constants and structure. It is used under the MIT licence in [`NOTICE`](NOTICE).

---

<sub>By <a href="https://github.com/sharathsrini">Sharath Srinivasan</a> · more work at <a href="https://sharathsrini.github.io">sharathsrini.github.io</a></sub>
