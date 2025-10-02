import numpy as np
from scipy import stats

consumption_data = np.array([30, 32, 31, 29, 120, 33, 30, 28])

z_scores = np.abs(stats.zscore(consumption_data))

anomalies = consumption_data[z_scores > 2.5]
print("Anomalous Consumption Values:", anomalies)
