# Paired measurements

Each row includes every pair. Disabled and default are separate medians. The ratio column uses the median of within-round ratios. Higher than 1 favors the default. The two order columns split the ratios by which arm ran first. The range includes the lowest and highest pair.

The last section compares the two seven-token requests. Both values are third-request rate divided by first-request rate in the same process. The ratio compares those changes within each round.

## AVX2

| Request | Metric | Disabled | Default | Ratio | Wins | Disabled first | Default first | Range |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Server | Startup (ms) | 175.108 | 178.458 | 0.9841 | 5/12 | 0.9841 | 1.1580 | 0.616–4.366 |
| First 7 | Prompt (ms) | 26.015 | 26.503 | 0.9450 | 5/12 | 0.9450 | 0.9822 | 0.769–1.404 |
| First 7 | First token (ms) | 26.806 | 28.126 | 0.9695 | 5/12 | 0.9695 | 0.9831 | 0.765–1.398 |
| First 7 | Completion (ms) | 1100.348 | 1246.029 | 0.8753 | 3/12 | 0.8640 | 0.8893 | 0.623–1.808 |
| First 7 | Server tokens/s | 118.189 | 104.283 | 0.8767 | 3/12 | 0.8621 | 0.8856 | 0.619–1.826 |
| First 7 | Client tokens/s | 118.193 | 104.280 | 0.8772 | 3/12 | 0.8620 | 0.8862 | 0.619–1.827 |
| First 7 | First 16 gaps (tokens/s) | 131.468 | 121.641 | 0.9130 | 2/12 | 0.9664 | 0.8594 | 0.268–2.418 |
| First 7 | Last 64 gaps (tokens/s) | 132.640 | 116.668 | 0.9335 | 4/12 | 0.7642 | 0.9883 | 0.608–1.847 |
| First 7 | Gap p95 (ms) | 10.671 | 14.656 | 0.7707 | 3/12 | 0.7145 | 0.8698 | 0.446–1.418 |
| First 7 | Longest gap (ms) | 66.876 | 153.019 | 1.0362 | 6/12 | 1.0362 | 0.9693 | 0.090–2.679 |
| Middle 128 | Prompt (ms) | 304.062 | 220.964 | 1.4089 | 11/12 | 1.5357 | 1.3340 | 0.847–1.931 |
| Middle 128 | First token (ms) | 310.909 | 222.454 | 1.4103 | 11/12 | 1.5166 | 1.3173 | 0.828–1.928 |
| Middle 128 | Completion (ms) | 1640.707 | 1529.575 | 1.0067 | 6/12 | 1.0538 | 1.0067 | 0.832–2.941 |
| Middle 128 | Server tokens/s | 96.352 | 96.221 | 0.9496 | 5/12 | 0.9810 | 0.9496 | 0.746–3.197 |
| Middle 128 | Client tokens/s | 96.175 | 96.212 | 0.9517 | 5/12 | 0.9789 | 0.9517 | 0.745–3.201 |
| Middle 128 | First 16 gaps (tokens/s) | 133.797 | 130.908 | 0.9661 | 4/12 | 0.9661 | 0.9723 | 0.501–7.894 |
| Middle 128 | Last 64 gaps (tokens/s) | 92.314 | 96.679 | 0.9373 | 5/12 | 0.8222 | 1.1324 | 0.601–1.546 |
| Middle 128 | Gap p95 (ms) | 13.159 | 14.407 | 1.0055 | 6/12 | 0.9409 | 1.0662 | 0.639–12.030 |
| Middle 128 | Longest gap (ms) | 185.924 | 173.103 | 1.1022 | 7/12 | 1.0760 | 1.1022 | 0.130–26.694 |
| Final 7 | Prompt (ms) | 28.098 | 26.062 | 1.0420 | 9/12 | 1.0062 | 1.1563 | 0.691–2.152 |
| Final 7 | First token (ms) | 29.453 | 28.311 | 1.0815 | 8/12 | 1.0639 | 1.1071 | 0.597–2.067 |
| Final 7 | Completion (ms) | 1029.235 | 1010.252 | 1.0169 | 7/12 | 0.9966 | 1.0433 | 0.668–1.835 |
| Final 7 | Server tokens/s | 127.036 | 129.346 | 1.0102 | 6/12 | 0.9969 | 1.0382 | 0.659–1.828 |
| Final 7 | Client tokens/s | 127.218 | 129.551 | 1.0099 | 6/12 | 0.9932 | 1.0403 | 0.659–1.828 |
| Final 7 | First 16 gaps (tokens/s) | 134.250 | 144.176 | 1.0323 | 9/12 | 1.0694 | 1.0227 | 0.661–1.615 |
| Final 7 | Last 64 gaps (tokens/s) | 131.090 | 121.938 | 0.9572 | 4/12 | 0.9597 | 0.9567 | 0.498–2.129 |
| Final 7 | Gap p95 (ms) | 11.373 | 12.798 | 0.9735 | 6/12 | 0.9735 | 0.9834 | 0.613–1.383 |
| Final 7 | Longest gap (ms) | 18.181 | 21.819 | 0.8704 | 6/12 | 0.6470 | 1.7511 | 0.058–16.175 |
| Final / first | Server rate change | 1.056 | 1.139 | 1.0887 | 9/12 | 1.0616 | 1.1605 | 0.590–2.671 |
| Final / first | Client rate change | 1.059 | 1.140 | 1.0881 | 9/12 | 1.0587 | 1.1630 | 0.593–2.681 |
| Final / first | Last 64 gaps rate change | 0.950 | 0.990 | 1.0268 | 7/12 | 0.9918 | 1.0765 | 0.476–3.225 |

## AVX-512VL

| Request | Metric | Disabled | Default | Ratio | Wins | Disabled first | Default first | Range |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Server | Startup (ms) | 155.667 | 154.064 | 1.0677 | 7/12 | 1.3613 | 1.0348 | 0.431–3.989 |
| First 7 | Prompt (ms) | 18.533 | 17.157 | 1.0367 | 8/12 | 1.0511 | 1.0213 | 0.420–1.215 |
| First 7 | First token (ms) | 19.574 | 18.569 | 0.9951 | 6/12 | 0.9857 | 1.0226 | 0.347–1.226 |
| First 7 | Completion (ms) | 876.735 | 813.224 | 1.1611 | 7/12 | 1.1881 | 1.0339 | 0.741–1.459 |
| First 7 | Server tokens/s | 148.476 | 159.983 | 1.1645 | 7/12 | 1.1933 | 1.0324 | 0.740–1.465 |
| First 7 | Client tokens/s | 148.536 | 160.003 | 1.1642 | 7/12 | 1.1934 | 1.0321 | 0.737–1.466 |
| First 7 | First 16 gaps (tokens/s) | 157.705 | 165.623 | 1.0030 | 6/12 | 0.9747 | 1.0756 | 0.247–2.740 |
| First 7 | Last 64 gaps (tokens/s) | 142.678 | 157.353 | 1.1750 | 9/12 | 1.2241 | 1.0010 | 0.707–1.468 |
| First 7 | Gap p95 (ms) | 9.444 | 9.495 | 1.0325 | 6/12 | 1.0942 | 0.9782 | 0.696–1.681 |
| First 7 | Longest gap (ms) | 20.758 | 13.383 | 1.6215 | 7/12 | 1.6215 | 1.4840 | 0.048–13.644 |
| Middle 128 | Prompt (ms) | 192.221 | 138.699 | 1.3887 | 10/12 | 1.4537 | 1.1386 | 0.852–1.880 |
| Middle 128 | First token (ms) | 196.061 | 143.202 | 1.3730 | 10/12 | 1.4233 | 1.1018 | 0.853–1.872 |
| Middle 128 | Completion (ms) | 1263.412 | 1080.501 | 1.2115 | 9/12 | 1.2115 | 1.2494 | 0.865–1.550 |
| Middle 128 | Server tokens/s | 118.404 | 135.183 | 1.1807 | 9/12 | 1.1803 | 1.2548 | 0.787–1.524 |
| Middle 128 | Client tokens/s | 118.404 | 135.540 | 1.1833 | 9/12 | 1.1833 | 1.2576 | 0.787–1.533 |
| Middle 128 | First 16 gaps (tokens/s) | 143.823 | 152.067 | 1.1212 | 7/12 | 1.1308 | 1.0695 | 0.604–2.488 |
| Middle 128 | Last 64 gaps (tokens/s) | 122.420 | 137.167 | 1.1228 | 9/12 | 1.0142 | 1.2874 | 0.683–1.511 |
| Middle 128 | Gap p95 (ms) | 11.294 | 10.228 | 1.1076 | 7/12 | 1.0461 | 1.5056 | 0.419–2.380 |
| Middle 128 | Longest gap (ms) | 128.454 | 36.980 | 3.4101 | 9/12 | 3.4101 | 3.2000 | 0.139–14.488 |
| Final 7 | Prompt (ms) | 18.234 | 16.947 | 1.1182 | 8/12 | 1.0708 | 1.3387 | 0.619–1.796 |
| Final 7 | First token (ms) | 19.515 | 17.773 | 1.1409 | 9/12 | 1.1009 | 1.3646 | 0.546–1.865 |
| Final 7 | Completion (ms) | 857.302 | 847.137 | 1.0206 | 7/12 | 0.9870 | 1.0396 | 0.784–1.506 |
| Final 7 | Server tokens/s | 152.420 | 153.554 | 1.0129 | 7/12 | 0.9843 | 1.0375 | 0.779–1.505 |
| Final 7 | Client tokens/s | 152.758 | 153.597 | 1.0136 | 7/12 | 0.9843 | 1.0336 | 0.779–1.505 |
| Final 7 | First 16 gaps (tokens/s) | 164.207 | 168.634 | 0.9946 | 6/12 | 0.9367 | 0.9946 | 0.416–1.161 |
| Final 7 | Last 64 gaps (tokens/s) | 146.896 | 152.094 | 0.9850 | 5/12 | 1.0500 | 0.9800 | 0.653–1.736 |
| Final 7 | Gap p95 (ms) | 9.504 | 9.415 | 1.0582 | 7/12 | 1.0061 | 1.0828 | 0.602–1.502 |
| Final 7 | Longest gap (ms) | 18.204 | 22.233 | 1.0392 | 7/12 | 1.0557 | 1.0043 | 0.080–15.671 |
| Final / first | Server rate change | 1.093 | 0.950 | 0.9927 | 6/12 | 0.9025 | 1.0293 | 0.655–2.032 |
| Final / first | Client rate change | 1.093 | 0.948 | 0.9923 | 6/12 | 0.9044 | 1.0276 | 0.653–2.041 |
| Final / first | Last 64 gaps rate change | 1.003 | 0.936 | 0.9752 | 6/12 | 0.8926 | 1.0685 | 0.577–1.789 |
