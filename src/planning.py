from datetime import datetime, time, timedelta


def prepare_windows(day, peaks, lead):
    midnight = datetime.combine(day,time())
    windows = []
    for hour in sorted(p["hour"] for p in peaks):
        start = midnight + timedelta(hours=hour, minutes=-lead)
        end = midnight + timedelta(hours=hour+1)
        if windows and start <= windows[-1][1]:
            windows[-1] = (windows[-1][0],end)
        else:
            windows.append((start,end))
    return windows
