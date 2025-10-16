# importando as bibliotecas necessárias
import os
import logging
import datetime
import jwt
from functools import wraps

from flask import Flask, request, jsonify
import joblib
import numpy as np
from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime
from sqlalchemy.orm import sessionmaker, declarative_base

# Configurações iniciais e constantes do JWT
JWT_SECRET = "MEU_SEGREDO_AQUI"
JWT_ALGORITHM = "HS256"
JWT_EXP_DELTA_SECONDS = 3600

# Configuração do logging
logging.basicConfig(level=logging.INFO)
# definindo o logger
logger = logging.getLogger("api_modelo")

# definindo url do banco e criando a engine
DB_URL = "sqlite:///predictions.db"
engine = create_engine(DB_URL, echo=False)
# criando a base e a sessão
Base = declarative_base()
SessionLocal = sessionmaker(bind=engine)

# Definindo o modelo de dados para armazenar as predições
class Prediction(Base):
    __tablename__ = "predictions"
    id = Column(Integer, primary_key=True, autoincrement=True)
    sepal_length = Column(Float, nullable=False)
    sepal_width = Column(Float, nullable=False)
    petal_length = Column(Float, nullable=False)
    petal_width = Column(Float, nullable=False)
    predicted_class = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

# criando as tabelas    
Base.metadata.create_all(engine)

# carregando o modelo treinado
model = joblib.load("modelo_iris.pkl")
# verificando se o modelo foi carregado
logger.info("Modelo carregado com sucesso.")

# criando a aplicação Flask
app = Flask(__name__)
# cache simples em memória
predictions_cache = {}

# Usuário e senha para autenticação (em um caso real, use um banco de dados seguro)
TEST_USERNAME = "admin"
TEST_PASSWORD = "secret"

# Função para criar um token JWT
def create_token(username):
    # definindo o payload do token
    payload = {
        'username': username,
        'exp': datetime.datetime.utcnow() + datetime.timedelta(seconds=JWT_EXP_DELTA_SECONDS)
    }
    # criando o token
    token = jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)
    # retornando o token
    return token

# Decorador para proteger endpoints com token JWT
def token_required(f):
    # Mantém as propriedades originais da função decorada (nome, docstring, etc.)
    @wraps(f)
    # Define a função interna que será chamada no lugar da original
    def decorated(*args, **kwargs):
        # Chama a função original com os argumentos recebidos
        return f(*args, **kwargs)
    # Retorna a função decorada
    return decorated

# Endpoint para login e obtenção do token
@app.route('/login', methods=['POST'])
def login():
    # obtendo os dados do corpo da requisição
    data = request.json
    # obtendo o nome de usuário e a senha
    username = data.get('username')
    password = data.get('password')
    
    # verificando as credenciais
    if username == TEST_USERNAME and password == TEST_PASSWORD:
        # criando o token
        token = create_token(username)
        # retornando o token
        return jsonify({'token': token})
    else:
        # retornando uma mensagem de erro
        return jsonify({'message': 'Invalid credentials'}), 401
    
# Endpoint protegido por token para obter predição
@app.route('/predict', methods=['POST'])
@token_required
def predict():
    """
    Endpoint protegido por token para obter predição.
    Corpo (JSON):
    {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2
    }
    """
    # obtendo os dados do corpo da requisição
    data = request.get_json(force=True)
    try:
        # obtendo os valores dos parâmetros
        sepal_length = float(data['sepal_length'])
        sepal_width = float(data['sepal_width'])
        petal_length = float(data['petal_length'])
        petal_width = float(data['petal_width'])
    except (KeyError, ValueError) as e:
        # retornando uma mensagem de erro
        logger.error(f"Invalid input data: {e}")
        return jsonify({'error': 'Invalid input data'}), 400
    
    # Captação simples em memória de predições
    features = (sepal_length, sepal_width, petal_length, petal_width)
    # verificando se a predição já está no cache
    if features in predictions_cache:
        # log de cache hit
        logger.info("Cache hit para features: %s", features)
        # retornando a predição do cache
        predicted_class = predictions_cache[features]
    else:
        # input_data deve ser array bidimensional
        input_data = np.array([features])
        # realizando a predição
        prediction = model.predict(input_data)
        # obtendo a classe prevista
        predicted_class = int(prediction[0])
        
        # armazenando a predição no cache
        predictions_cache[features] = predicted_class
        logger.info("Cache updated com features: %s", features)
        
    # instanciando a sessão do banco
    db = SessionLocal()
    # criando o objeto Prediction
    new_pred = Prediction(...)
    # adicionando e comitando a predição no banco
    db.add(new_pred)
    db.commit()
    db.close()
    
# função para listar as predições armazenadas protegidas por token  
@app.route('/predictions', methods=['GET'])
@token_required
def list_predictions():
    """
    Lista as predições armazenadas no banco.
    Parâmetros opcionais (via query string):
        -limit (int): número de registros a retornar (default 10)
        -offset (int): número de registros a pular (default 0)
    Exemplo: 
        - /predictions?limit=5&offset=10
    """
    # obtendo os parâmetros da query string
    limit = int(request.args.get('limit', 10))
    offset = int(request.args.get('offset', 0))
    
    # obtendo as predições do banco
    db = SessionLocal()
    preds = db.query(Prediction).order_by(Prediction.id.desc()).limit(limit).offset(offset).all()
    db.close()
    results = []
    # iterando sobre as predições
    for p in preds:
        # adicionando o resultado formatado à lista
        results.append({
            "id": p.id,
            "sepal_length": p.sepal_length,
            "sepal_width": p.sepal_width,
            "petal_length": p.petal_length,
            "petal_width": p.petal_width,
            "predicted_class": p.predicted_class,
            "created_at": p.created_at.isoformat()
        })
    # retornando os resultados
    return jsonify(results)

# rodando a aplicação
if __name__ == '__main__':
    app.run(debug=True)
    


