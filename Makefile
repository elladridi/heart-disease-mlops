IMAGE_NAME ?= fastapi-mlflow-app
CONTAINER_NAME ?= heart-api
HOST_PORT ?= 8000
DOCKERHUB_IMAGE ?=

.PHONY: docker-build docker-run docker-stop docker-logs docker-push

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run: docker-build
	-docker rm -f $(CONTAINER_NAME)
	docker run -d --name $(CONTAINER_NAME) -p $(HOST_PORT):8000 $(IMAGE_NAME)

docker-stop:
	-docker stop $(CONTAINER_NAME)
	-docker rm $(CONTAINER_NAME)

docker-logs:
	docker logs -f $(CONTAINER_NAME)

docker-push: docker-build
	@test -n "$(DOCKERHUB_IMAGE)" || (echo "Set DOCKERHUB_IMAGE to your Docker Hub image name"; exit 1)
	docker tag $(IMAGE_NAME) $(DOCKERHUB_IMAGE)
	docker push $(DOCKERHUB_IMAGE)
