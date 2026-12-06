"""Load Capital Bikeshare's public GBFS 2.3 station readings."""
import json
from urllib.request import urlopen
import time

DISCOVERY="https://gbfs.capitalbikeshare.com/gbfs/2.3/gbfs.json"


def fetch(url):
    with urlopen(url,timeout=6) as response:
        return json.load(response)


def inventory():
    feeds={item["name"]:item["url"] for item in fetch(DISCOVERY)["data"]["en"]["feeds"]}
    info=fetch(feeds["station_information"])
    status=fetch(feeds["station_status"])
    names={s["station_id"]:s["name"] for s in info["data"]["stations"]}
    return status["last_updated"],[(names[s["station_id"]],s) for s in status["data"]["stations"] if s["station_id"] in names]


def queues(snapshot,threshold,now=None):
    updated, stations=snapshot
    now=time.time() if now is None else now
    bikes,docks=[],[]
    for name,s in stations:
        if min(updated,s["last_reported"]) < now-300 or not s["is_installed"]:
            continue
        row={"Station":name,"Bikes":s["num_bikes_available"],"Open docks":s["num_docks_available"]}
        if s["is_renting"] and row["Bikes"]<=threshold:
            bikes.append(row)
        if s["is_returning"] and row["Open docks"]<=threshold:
            docks.append(row)
    return sorted(bikes,key=lambda r:r["Bikes"]),sorted(docks,key=lambda r:r["Open docks"])
