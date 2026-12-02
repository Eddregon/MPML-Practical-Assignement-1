# Base image
FROM ubuntu:22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive

# Install dependencies
RUN apt-get update && apt-get install -y \
    openjdk-11-jdk \
    wget \
    python3-pip \
    curl && \
    apt-get clean

# Use the Java installation selected by Ubuntu on both AMD64 and ARM64.
RUN ln -s "$(dirname "$(dirname "$(readlink -f /usr/bin/java)")")" /opt/java
ENV JAVA_HOME=/opt/java

# Install Kafka
WORKDIR /opt

#Add assignment files
COPY notebooks/support/test_spark.ipynb ./test_spark.ipynb

# Uprade pip and install dependencies
RUN pip3 install --upgrade pip
COPY requirements.txt /requirements.txt
RUN pip3 install -r /requirements.txt

# Expose ports
EXPOSE 8888

RUN ls

# Add entrypoint script
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
RUN sed -i 's/\r$//' /entrypoint.sh

# Default command
CMD ["/entrypoint.sh"]
