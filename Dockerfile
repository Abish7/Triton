FROM nvcr.io/nvidia/tritonserver:24.05-py3
COPY model_repository /models

# Base image from NVIDIA NGC (Triton server)
#FROM nvcr.io/nvidia/tritonserver:24.05-py3

# Copy your model repo into the image
#COPY model_repository /models

# Optionally set the default command (or omit if you want to specify it at runtime)
CMD ["tritonserver", "--model-repository=/models"]
