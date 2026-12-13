# IRIS instance dedicated to the embedding-dimension retrieval experiment.
#
# Nothing in here is shared with c:\dev\fhirsql3. Different image, different
# container name, different port, different namespace. The only thing this
# instance ever holds is the LIMIT benchmark.
#
# Vector support history, so the tag is not guessed:
#   VECTOR type + VECTOR_COSINE   -> IRIS 2024.1
#   HNSW index on a vector column -> IRIS 2025.1
# 2026.1 therefore has both. The community edition needs no licence key.
ARG IRIS_IMAGE=intersystems/iris-community:2026.1
FROM ${IRIS_IMAGE}

USER root
# Give the harness a place to write that is not inside the install tree.
RUN mkdir -p /opt/limit && chown ${ISC_PACKAGE_MGRUSER:-irisowner}:${ISC_PACKAGE_IRISGROUP:-irisowner} /opt/limit
USER ${ISC_PACKAGE_MGRUSER:-irisowner}

COPY --chown=${ISC_PACKAGE_MGRUSER:-irisowner} iris.script /opt/limit/iris.script

# Build the namespace and schema into the image so a fresh `docker compose up`
# is immediately usable and the experiment is reproducible from nothing.
RUN iris start IRIS quietly \
 && iris session IRIS -U %SYS < /opt/limit/iris.script \
 && iris stop IRIS quietly
