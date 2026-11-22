FROM vllm/vllm-openai:latest
ENTRYPOINT []
ENV PIP_ROOT_USER_ACTION=ignore
RUN apt-get update && apt-get install -y --no-install-recommends git libegl1 libgles2 libgl1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir mediapipe==1.2.3 opencv-python-headless scipy "trimesh>=4.11" click huggingface_hub pillow tqdm requests
RUN pip install --no-cache-dir --no-deps "git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37" \
 && pip install --no-cache-dir --no-deps "git+https://github.com/EasternJournalist/pipeline.git@1c511390d90226c00c101f34b84df26a0f8789b4" \
 && pip install --no-cache-dir --no-deps "git+https://github.com/microsoft/MoGe.git"
WORKDIR /work
