## 1. Dataset Selection
*  Dataset: PhysioNet EEG Motor Movement/Imagery Database (EEGMMIDB).
* Subjects: 21–50 (30 subjects).
* Runs: Run 1 (eyes open) and Run 2 (eyes closed).
* Channels: Fp1 and Fp2.
* Sampling frequency: 160 Hz.

## 2. Data Quality Assessment
* All selected recordings are checked before feature extraction.
* Channel names were normalised by converting them to lowercase and removing punctuation, allowing channels such as `Fp1.` and `Fp2.` to be identified consistently as Fp1 and Fp2. The     original channel names were retained in the audit record.
*  Quality checks include missing values, infinite values, flat sections, unusually large amplitudes and possible clipping.
* The eyes-open recordings with relatively large amplitudes were retained rather than removed during preprocessing.

## 3. Preprocessing
* Band-pass FIR filtering: 1–40 Hz.
* Zero-phase filtering.
* Non-overlapping windows of 6 seconds (960 samples).
* Incomplete segments at the end of recordings are discarded.

![EEG signal before and after filtering of subject S01R01](Results/filtered%20EEG%20images.png)
## 4. Baseline Features
* Welch power spectral density is used for band-power estimation.
* Frequency bands: delta, theta, alpha, beta and gamma.
*  Hjorth activity, mobility and complexity are calculated separately for Fp1 and Fp2.

## 5. Recurrence Analysis
* The time-delay embedding method was used to reconstruct the phase space using Taken's embedding theorem from the one-dimensional EEG signals. The time delay ($\tau$) was selected using the autocorrelation function (ACF), considering the first lag at which the autocorrelation falls below 1/e of its zero-lag value. This criterion was chosen to identify a delay at which the temporal correlation between signal samples has sufficiently decreased while retaining the underlying dynamical information.

* The embedding dimension (m) was determined using the False Nearest Neighbours (FNN) method. FNN identifies the minimum embedding dimension required to reduce false neighbours arising from projection of the higher-dimensional dynamics into a lower-dimensional space.
Separate embedding parameters were considered for Fp1 and Fp2 because the two electrodes may exhibit different temporal characteristics, even though both are located in the frontal region. The same parameter-selection procedure will be applied independently to each channel. All data-dependent parameter selection will use training subjects only to prevent information leakage from the test subjects.

The below figure represents the percentage of false nearest neighbors with increasing embedding dimension. The percentage significantly reduced above the dimension m=6 so we can fix the embedding dimension to be 6 for both Fp1 and Fp2. 

![FNN plot for Fp1](Embedding%20Dimension%20calculation/FNN-%20S022R01_Fp1.png)
![FNN plot for Fp1](Embedding%20Dimension%20calculation/FNN-S021R01_%20Fp2.png)
![FNN plot for Fp1](Embedding%20Dimension%20calculation/FNN_S021R02_Fp1.png)
![FNN plot for Fp1](Embedding%20Dimension%20calculation/FNN_S022R01_Fp2.png)


* The target recurrence rate of 5% was selected for the primary recurrence analysis. A recurrence-rate-based thresholding approach was preferred over a fixed distance threshold because the amplitude and distance distributions may vary between EEG windows. Maintaining a common recurrence density allows the structural properties of recurrence plots to be compared under similar recurrence conditions. The selected value of 5% represents a relatively sparse recurrence structure while retaining sufficient recurrence points for calculating RQA and recurrence-network measures. Sensitivity analyses will therefore be performed using target recurrence rates of 3% and 6% to examine the robustness of the extracted features.

* The main diagonal and temporally adjacent recurrence points will be excluded using a Theiler window to reduce trivial recurrences arising from temporal proximity.
*  Minimum diagonal line length: 2.
*  Minimum vertical line length: 2.



## 6. Recurrence network construction

The recurrence matrix will also be interpreted as the adjacency matrix of an undirected, unweighted recurrence network. The same recurrence matrix will be used for both RQA and recurrence-network analysis to ensure consistency between the two approaches. Network connectivity will be examined using the eigenvalues of the graph Laplacian. In particular, the second-smallest eigenvalue, known as algebraic connectivity, will be used to determine whether the network is connected. Since a 5% recurrence rate does not guarantee network connectivity, the recurrence threshold $\epsilon$ is adjusted to get fully connected networks and will be investigated separately by increasing the recurrence threshold when necessary. The resulting recurrence rate and threshold will be reported to account for changes in network density.

## 7. Reproducibility
- The analysis is organised into separate Python scripts.
- Common parameters are maintained in config.py.
- The main pipeline is executed using main.py.
