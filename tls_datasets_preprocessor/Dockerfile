# Use Python 3.10 as the base image
FROM python:3.10-slim

# Set the working directory
WORKDIR /app

# Environment variables
ENV PYTHONUNBUFFERED=1

# Copy the requirements file
COPY requirements.txt .

# Install the dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy your project files into a subdirectory named after your package
COPY . tls_datasets_preprocessor

# Update the entrypoint to run your script from its new location
ENTRYPOINT ["python", "-m", "tls_datasets_preprocessor.src.scripts.run"]
