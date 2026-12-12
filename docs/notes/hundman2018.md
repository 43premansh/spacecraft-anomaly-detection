# Notes: Hundman et al. (KDD 2018)

**Paper:** Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding
**Link:** https://arxiv.org/abs/1802.04431
**Read today (Dec 9):** sections 1–3. Section 3.2 (thresholding) gets a slow second read on Dec 19.

## Answer these in your own words (5 bullets minimum)
1. What problem does the Mars/SMAP operations team actually have? Why aren't fixed limits enough?
2. What exactly is the model's input and output? (Hint: telemetry + command encodings in, future telemetry values out.)
3. Why forecast and threshold the error instead of training a classifier on labelled anomalies?
4. What is a "point" vs a "contextual" anomaly?
5. In one paragraph: how is the threshold chosen without assuming the errors are Gaussian?

## My notes

**1. The problem.** SMAP and MSL send back thousands of telemetry channels. Today's alarms are fixed limits set by hand by experts, which don't scale and miss contextual and collective anomalies (values that look normal on their own). The system must catch real anomalies while keeping false positives low, because too many false alarms make operators stop trusting it.

**2. Input and output.** One LSTM model per channel. Input: a window of the last ~250 timesteps of that channel's telemetry plus one-hot encoded commands. Output: that channel's next value(s). The prediction error e = |actual - predicted| is smoothed (EWMA) and compared with a dynamic threshold; errors above it are flagged as anomalies.

**3. Why forecast instead of classify.** Labelled anomalies are rare (too few examples, heavily imbalanced), and future anomalies may be types never seen before. Forecasting learns normal behaviour from plentiful unlabelled nominal data, so anything the model can't predict is flagged, including new anomaly types. The error signal also shows where and how much the behaviour deviated, which makes alarms interpretable.

**4. Point vs contextual anomalies.** A point anomaly is a value in a low-density region overall: far outside anything normal for that channel. A contextual anomaly is a value inside the normal global range that is abnormal given its context (recent pattern or the commands being sent). Collective anomalies are sequences that are abnormal together even if each point looks fine.

**5. Nonparametric dynamic threshold.** Threshold eps = mean(e_s) + z * std(e_s) on the smoothed errors, with z chosen from a set of candidates. For each z, remove the errors above eps and measure how much the mean and std of the remaining errors drop. Choose z = argmax of (delta_mean/mean + delta_std/std) / (|e_a| + |E_seq|^2), where |e_a| is the number of anomalous points and |E_seq| the number of separate anomalous sequences. The numerator rewards cutting off real outliers; the denominator penalises flagging too much, especially many scattered events. It is nonparametric because it never assumes the errors follow a Gaussian or any distribution: it empirically finds the cut that best separates the extreme errors.

## Explain-it check (Dec 12)
1. **40 °C in limits, but should have dropped after heater-off.** Contextual anomaly. Rolling z-score and Isolation Forest look only at values (or value windows) without the command context, so both will likely miss it. PCA reconstruction only catches it if the command columns are included and the value/command combination is unusual.
2. **Why smooth errors.** LSTMs mis-predict sudden but normal jumps, giving one-step error spikes. EWMA damps isolated spikes while a sustained deviation stays high. Without smoothing, every normal step change becomes a false positive.
3. **Drop the denominator.** Then nothing penalises flagging more points. The lowest z (cut away the most) usually gives the biggest drop in mean and std, so the method turns greedy: many small, scattered false positives.
4. **Pruning: big precision gain, small recall loss.** Real anomalies have a maximum error far above the noise floor, so they survive the percent-drop test. False positives are bumps barely above the threshold, close to the largest normal error, so they get pruned. Precision 48.9 → 87.5 %, recall 84.8 → 80.0 %.
5. **Why 87.5 % precision is optimistic.** (a) They only scored 5-day windows that contain a known anomaly, which implicitly assumes one anomaly every 5 days; (b) channels with no anomaly were not processed at all, so their false positives are never counted. Also p and z were tuned on the same labelled data.

## Questions I still have
- Predict 1 step (paper, l_p = 1) or 10 steps (telemanom code, CLAUDE.md)? Decide before Dec 17.
- Alignment: errors start at index l_s of the test series; shift indices before comparing with `anomaly_sequences`.

