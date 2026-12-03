FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3-openems python3-numpy \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/falcomm
COPY em_matching/__init__.py em_matching/geometry.py em_matching/solve_openems.py em_matching/touchstone.py em_matching/
ENTRYPOINT ["/usr/bin/python3", "-m", "em_matching.solve_openems"]
