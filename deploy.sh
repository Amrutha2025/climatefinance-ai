#!/bin/bash

# ClimateFinance AI - Docker Deployment Script
# This script helps deploy the application using Docker

set -e

echo "🌍 ClimateFinance AI - Docker Deployment Script"
echo "=========================================="

# Configuration
IMAGE_NAME="climatefinance-ai"
CONTAINER_NAME="climate-app"
PORT="8501"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Docker is installed
check_docker() {
    if ! command -v docker &> /dev/null; then
        print_error "Docker is not installed or not in PATH"
        echo "Please install Docker from: https://docs.docker.com/get-docker/"
        exit 1
    fi
    print_status "Docker is installed and available"
}

# Stop and remove existing container
cleanup_container() {
    print_status "Cleaning up existing containers..."
    
    if docker ps -q -f name=$CONTAINER_NAME; then
        print_warning "Stopping existing container: $CONTAINER_NAME"
        docker stop $CONTAINER_NAME
        docker rm $CONTAINER_NAME
        print_status "Container stopped and removed"
    else
        print_status "No existing container found"
    fi
}

# Build Docker image
build_image() {
    print_status "Building Docker image: $IMAGE_NAME"
    
    if docker build -t $IMAGE_NAME .; then
        print_status "✅ Docker image built successfully"
    else
        print_error "❌ Docker image build failed"
        exit 1
    fi
}

# Run Docker container
run_container() {
    print_status "Starting container: $CONTAINER_NAME"
    
    # Create data directories if they don't exist
    mkdir -p data models
    
    # Run the container
    docker run -d \
        --name $CONTAINER_NAME \
        -p $PORT:8501 \
        -e STREAMLIT_SERVER_PORT=$PORT \
        -e STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
        -v "$(pwd)/data:/app/data" \
        -v "$(pwd)/models:/app/models" \
        --restart unless-stopped \
        $IMAGE_NAME
    
    if [ $? -eq 0 ]; then
        print_status "✅ Container started successfully"
        print_status "🌐 Application available at: http://localhost:$PORT"
        print_status "📊 View logs with: docker logs -f $CONTAINER_NAME"
        print_status "🛑 Stop with: docker stop $CONTAINER_NAME"
    else
        print_error "❌ Failed to start container"
        exit 1
    fi
}

# Health check
health_check() {
    print_status "Performing health check..."
    
    sleep 5  # Wait for container to start
    
    if curl -f http://localhost:$PORT/_stcore/health &> /dev/null; then
        print_status "✅ Health check passed - Application is running"
    else
        print_warning "⚠️  Health check failed - Container may still be starting"
        print_warning "   Check logs with: docker logs -f $CONTAINER_NAME"
    fi
}

# Show logs
show_logs() {
    print_status "Showing container logs (Ctrl+C to exit)..."
    docker logs -f $CONTAINER_NAME
}

# Stop container
stop_container() {
    print_status "Stopping container: $CONTAINER_NAME"
    docker stop $CONTAINER_NAME
    print_status "Container stopped"
}

# Main deployment function
deploy() {
    print_status "Starting deployment process..."
    
    check_docker
    cleanup_container
    build_image
    run_container
    health_check
    
    print_status "🎉 Deployment completed successfully!"
    echo ""
    echo "📋 Quick Commands:"
    echo "   View logs: docker logs -f $CONTAINER_NAME"
    echo "   Stop app: docker stop $CONTAINER_NAME"
    echo "   Restart: docker restart $CONTAINER_NAME"
    echo "   Access app: http://localhost:$PORT"
}

# Help function
show_help() {
    echo "ClimateFinance AI - Docker Deployment Script"
    echo ""
    echo "Usage: $0 [COMMAND]"
    echo ""
    echo "Commands:"
    echo "  deploy    - Build and run the application (default)"
    echo "  build     - Build Docker image only"
    echo "  run       - Run container only"
    echo "  logs      - Show container logs"
    echo "  stop      - Stop running container"
    echo "  cleanup   - Stop and remove container"
    echo "  health    - Perform health check"
    echo "  help      - Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 deploy    # Full deployment"
    echo "  $0 logs      # View logs"
    echo "  $0 stop      # Stop application"
}

# Command line argument handling
case "${1:-deploy}" in
    "deploy")
        deploy
        ;;
    "build")
        check_docker
        build_image
        ;;
    "run")
        check_docker
        run_container
        ;;
    "logs")
        show_logs
        ;;
    "stop")
        stop_container
        ;;
    "cleanup")
        cleanup_container
        ;;
    "health")
        health_check
        ;;
    "help"|"-h"|"--help")
        show_help
        ;;
    *)
        print_error "Unknown command: $1"
        show_help
        exit 1
        ;;
esac
