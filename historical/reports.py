import json
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
plt.rcParams['font.size'] = 12


strats_path = "strategies_reflex_qwen_32B_4bit_2att_natatl.json"
strat_file = open(strats_path, "r")
strats = json.load(strat_file)

count_fp_t1 = 0
count_fp_t2 = 0
for s in strats:
    if strats[s]["class"] == "fp" and strats[s]["retries"] == 1:
        count_fp_t1 += 1
    elif strats[s]["class"] == "fp" and strats[s]["retries"] == 2:
        count_fp_t2 += 1



prediction = []
true_label = []
time_intervals = []
for s in strats:
    time_intervals.append(strats[s]["time"])
    if strats[s]["class"] == "tp":
        prediction.append(1)
        true_label.append(1)
    elif strats[s]["class"] == "tn":
        prediction.append(0)
        true_label.append(0)
    elif strats[s]["class"] == "fp":
        if strats[s]["retries"] == 2:
            prediction.append(1)
            true_label.append(0)
        else:
            prediction.append(1)
            true_label.append(1)
    elif strats[s]["class"] == "fn":
        prediction.append(0)
        true_label.append(1)
    else:
        print("bad class")

print(classification_report(true_label, prediction))
print(confusion_matrix(true_label, prediction, labels=[0,1]))

disp = ConfusionMatrixDisplay.from_predictions(true_label, prediction)   #(confusion_matrix(true_label, prediction))
disp.figure_.tight_layout()
disp.plot()

plt.savefig("confusion_matrix.png")

import pandas as pd
import matplotlib.pyplot as plt



# 1. Convert the list of strings to Pandas Timedelta objects
# pd.to_timedelta is very robust and handles the "HH:MM:SS.ffffff" format automatically
try:
    td_series = pd.to_timedelta(time_intervals)

    # 2. Convert the timedeltas to a single numerical unit (e.g., Total Seconds)
    # This is necessary because histograms require numerical data
    seconds_data = td_series.total_seconds()

    # 3. Plot the Histogram
    plt.figure(figsize=(10, 6))

    # You can adjust the number of 'bins' to change the granularity of the bars
    plt.hist(seconds_data, bins=25, color='skyblue', edgecolor='black')

    plt.title('Distribution of Time Intervals')
    plt.xlabel('Duration (Seconds)')
    plt.ylabel('Frequency')
    plt.grid(axis='y', alpha=0.5)

    plt.tight_layout()

    # Save or show the plot
    plt.savefig('time_interval_histogram.png')
    plt.show()

except Exception as e:
    print(f"An error occurred during conversion or plotting: {e}")





