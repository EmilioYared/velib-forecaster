"""Load test: what-if predictions for known stations, with a few reads of the other endpoints.

    locust -f e2e/locustfile.py --headless -u 20 -r 5 -t 30s --host http://localhost:8000 \
           --csv build/load
"""

from __future__ import annotations

import os
import random

from locust import HttpUser, between, task

STATION = int(os.environ.get("LOAD_STATION", "213688169"))


class Visitor(HttpUser):
    wait_time = between(0.05, 0.3)

    @task(10)
    def what_if(self) -> None:
        bikes = random.randint(0, 20)
        payload = {"station_id": STATION, "bikes": bikes, "docks": 20 - bikes}
        with self.client.post("/predict", json=payload, catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"status {response.status_code}")
            elif not 0 <= response.json()["predicted_bikes"] <= 20:
                response.failure("prediction outside the station")

    @task(2)
    def model_info(self) -> None:
        self.client.get("/model-info")

    @task(1)
    def ready(self) -> None:
        self.client.get("/ready")
