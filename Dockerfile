# Utiliser une image Python 3.13 légère comme base
FROM python:3.11-slim

# Installer les dépendances système requises pour compiler le code C (ex: NumPy)
RUN apt-get update && apt-get install -y \
    build-essential \
    python3-dev \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Définir le répertoire de travail dans le conteneur
WORKDIR /app

# Copier le fichier requirements.txt en premier (optimise le cache de build Docker)
COPY requirements.txt .

# Mettre à jour pip et installer les dépendances Python
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copier le reste des fichiers du projet dans le conteneur
COPY . .

# Exposer les ports standards pour Flask (5000) et Jupyter (8888)
EXPOSE 5000 8888

# Commande par défaut pour lancer l'application Flask
# (Si ton fichier principal s'appelle différemment, tu pourras ajuster cette ligne)
CMD ["python", "app.py"]