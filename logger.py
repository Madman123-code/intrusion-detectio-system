import csv
import os
from datetime import datetime

# Create file if not exists
if not os.path.exists("logs.csv"):
    with open("logs.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Name", "Time", "Status"])

def log_event(name, status):
    time_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open("logs.csv", "a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([name, time_now, status])