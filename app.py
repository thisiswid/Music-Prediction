from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)

# Load the model
model = joblib.load("model.jlb")

@app.route("/")
def home():
    return render_template('index.html')

@app.route('/prediksi', methods=["POST"])
def prediksi():
    # Get the input values from the form
    danceability = float(request.form['danceability_%'])
    speechiness = float(request.form['speechiness_%'])
    artist_count = int(request.form['artist_count'])
    released_year = int(request.form['released_year'])
    valence = float(request.form['valence_%'])
    energy = float(request.form['energy_%'])
    in_spotify_charts = int(request.form['in_spotify_charts'])
    in_apple_charts = int(request.form['in_apple_charts'])
    in_deezer_charts = int(request.form['in_deezer_charts'])
    
    # Create a numpy array with all the features
    arr = np.array([[danceability, speechiness, artist_count, released_year, valence, energy, in_spotify_charts, in_apple_charts, in_deezer_charts]])
    
    # Make a prediction
    pred = model.predict(arr)
    
    # Map the prediction to the appropriate label
    label = "major" if pred[0] == 0 else "minor"
    
    # Return the result in the template
    return render_template('index.html', prediction="{}".format(label))

if __name__ == "__main__":
    app.run(debug=True)
