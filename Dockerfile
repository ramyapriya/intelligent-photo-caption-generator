FROM python:3.10-slim-bullseye
RUN pip3 install --upgrade pip
RUN apt-get update && apt-get -y install libgl1 libglib2.0-0
# install requirements
COPY requirements.txt .
RUN pip3 install -r requirements.txt
# remove requirements.txt
RUN rm requirements.txt

# Set the working directory to /workspace
WORKDIR /workspace
# Copy the rest of the code
COPY . /workspace/
