# ClimateFinance AI - Deployment Guide

## 🚀 Quick Start

### Option 1: Automated Deployment Script (Recommended)
```bash
# Clone and navigate to project
git clone <repository-url>
cd climatefinance-ai

# Deploy with one command
./deploy.sh deploy
```

### Option 2: Docker Compose
```bash
# Build and run
docker-compose up --build

# Access application
open http://localhost:8501
```

### Option 3: Manual Docker
```bash
# Build image
docker build -t climatefinance-ai .

# Run container
docker run -d -p 8501:8501 --name climate-app climatefinance-ai
```

## 📋 Deployment Options Comparison

| Method | Complexity | Portability | Best For |
|---------|-------------|-------------|----------|
| Deploy Script | ⭐ Easy | ⭐⭐⭐ | Quick deployment |
| Docker Compose | ⭐⭐ Medium | ⭐⭐⭐ | Development |
| Manual Docker | ⭐⭐⭐ Hard | ⭐⭐ | Custom configs |

## 🔧 Configuration

### Environment Variables
- `STREAMLIT_SERVER_PORT`: Port to run on (default: 8501)
- `STREAMLIT_SERVER_ADDRESS`: Bind address (default: 0.0.0.0)

### Volume Mounts
- `./data:/app/data`: Climate data storage
- `./models:/app/models`: ML model storage

### Health Check
- **Endpoint**: `http://localhost:8501/_stcore/health`
- **Interval**: Every 30 seconds
- **Timeout**: 30 seconds

## 🛠️ Troubleshooting

### Port Issues
```bash
# Check what's using port 8501
netstat -tulpn | grep :8501

# Kill process
sudo kill -9 <PID>

# Use different port
docker run -p 8502:8501 climatefinance-ai
```

### Build Issues
```bash
# Clear Docker cache
docker system prune -f

# Rebuild without cache
docker build --no-cache -t climatefinance-ai .

# Check Dockerfile
cat Dockerfile
```

### Runtime Issues
```bash
# View container logs
docker logs -f climate-app

# Access container shell
docker exec -it climate-app /bin/bash

# Check container status
docker ps -a | grep climate-app
```

### Permission Issues
```bash
# Fix volume permissions (Linux/macOS)
sudo chown -R $USER:$USER data models

# Make script executable
chmod +x deploy.sh
```

## 🌐 Access URLs

After successful deployment:

- **Local**: http://localhost:8501
- **Network**: http://[your-local-ip]:8501
- **External**: http://[your-public-ip]:8501

## 📊 Monitoring

### Health Monitoring
```bash
# Automated health check
curl -f http://localhost:8501/_stcore/health

# Continuous monitoring
watch -n 60 'curl -f http://localhost:8501/_stcore/health'
```

### Log Monitoring
```bash
# Follow logs
docker logs -f climate-app

# Log to file
docker logs -f climate-app >> climate.log 2>&1 &
```

## 🔄 Updates and Maintenance

### Update Application
```bash
# Stop container
docker stop climate-app

# Pull latest code
git pull origin main

# Rebuild and run
docker-compose up --build --force-recreate
```

### Backup Data
```bash
# Backup data directory
tar -czf climate-data-backup-$(date +%Y%m%d).tar.gz data/

# Backup models
tar -czf climate-models-backup-$(date +%Y%m%d).tar.gz models/
```

## 🏢 Production Considerations

### Security
- Use environment variables for API keys
- Enable HTTPS in production
- Implement authentication
- Regular security updates

### Performance
- Use SSD storage for better I/O
- Allocate sufficient memory (2GB+ recommended)
- Monitor resource usage

### Scaling
- Use Docker Swarm or Kubernetes for multiple instances
- Implement load balancing
- Consider cloud deployment for auto-scaling

## 📞 Support

### Common Issues
1. **Port conflicts**: Change port mapping
2. **Build failures**: Check Dockerfile syntax
3. **Permission errors**: Fix volume permissions
4. **Memory issues**: Increase Docker memory limits

### Get Help
- Check logs: `docker logs climate-app`
- Health check: `curl http://localhost:8501/_stcore/health`
- Documentation: See README.md
- Issues: Create GitHub issue

---

**ClimateFinance AI** - Deploy with confidence! 🌍
