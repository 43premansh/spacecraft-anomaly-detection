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

## Questions I still have

