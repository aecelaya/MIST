FROM hpcharbor.mdanderson.edu/aecelaya/lits-atr@sha256:a9dd852e542542298dbbbe2c7d470e3d78b6498f60e55430d1323bd62e982b69
USER root
COPY mist /opt/mist/mist
COPY pyproject.toml README.md LICENSE /opt/mist/
COPY experiments/lits_octree /opt/mist/experiments/lits_octree
RUN python -m pip install --no-deps --no-build-isolation /opt/mist
ENV PYTHONPATH=/opt/mist PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /opt/mist
USER 268360:600651
