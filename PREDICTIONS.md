\## 1. Baseline Features prediction



1\. Alpha-band power is expected to be higher during eyes-closed conditions than during eyes-open conditions.

2\. The EEG signal characteristics are expected to differ between the two conditions.

3\. Hjorth parameters may capture changes in signal activity and frequency characteristics.

Hjorth parameters will be extracted separately for each channel, providing three time-domain features: activity, mobility and complexity. I expect activity and mobility to be higher during the eyes-open (EO) condition. Similarly, Hjorth complexity is expected to increase during EO and decrease during the eyes-closed (EC) condition, as it reflects changes in the temporal characteristics of the EEG signal. Differences in these features may also be observed between Fp1 and Fp2.

I predict that the baseline feature set, consisting of absolute and relative band powers from delta to gamma and Hjorth parameters, will achieve a balanced accuracy of approximately 65–75% in cross-subject eyes-open vs eyes-closed classification.



\## 2. Recurrence based features



1\. Recurrence quantification measures such as determinism and laminarity may differ between eyes-open and eyes-closed conditions.

2\. Recurrence network measures, including clustering coefficient and characteristic path length, may provide additional information about signal dynamics.

3\. Recurrence-based features may capture differences that are not fully represented by conventional band-power features.



