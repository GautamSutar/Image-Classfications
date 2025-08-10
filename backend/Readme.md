pip install fastapi==0.115.0 uvicorn==0.30.6 pillow==10.4.0 python-multipart==0.0.9
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
uvicorn app.main:app --host 0.0.0.0 --port 8000
http://localhost:8000