from flask import Flask,request,jsonify
from flask_cors import CORS
from services.aiService import DebateConductor
from services.mlJudge import DebateRegressionJudge

app = Flask(__name__)
CORS(app) # Allow Cross-Origin Requests from the UI

# System Modules
conductor = DebateConductor()
ml_judge = DebateRegressionJudge()
ml_judge.train_model("historical_debates.csv")
print("ML Model Loaded Successfully!")

@app.route('/api/debate/start', methods=['POST'])
def start_debate():
    """Starts a new debate with Agent A."""

    # Receive topic from frontend
    data = request.json
    topic = data.get("topic")

    # Clear previous debate history
    conductor.debate_history.clear()

    # Generate first response from Agent A
    message = conductor.generate_agent_a_response(topic)

    # Send response back to frontend
    return jsonify({
        "status": "active",
        "agent": "A",
        "topic": topic,
        "message": message
    })


@app.route('/api/debate/next-turn', methods=['POST'])
def next_turn():
    """Generates the next debate turn."""

    # Receive data from frontend
    data = request.json

    topic = data.get("topic")
    last_speaker = data.get("last_speaker")
    last_message = data.get("last_message")

    # Store the previous message in debate history
    conductor.debate_history.append(f"Agent {last_speaker}: {last_message}")

    # Decide whose turn it is
    if last_speaker == "A":
        message = conductor.generate_agent_b_response(topic)
        next_agent = "B"
    else:
        message = conductor.generate_agent_a_response(topic)
        next_agent = "A"

    # Return the generated response
    return jsonify({
        "agent": next_agent,
        "message": message
    })

@app.route('/api/machine-learning/train', methods=['POST'])
def trigger_training():
    """Triggers the SciKit-Learn Regression Model Training Loop."""
    try:
        #train regression model and return evaluation_metrices
        accuracy_metrics = ml_judge.train_model("historical_debates.csv")
        return jsonify({
            "status": "Training Completed",
              "metrics": accuracy_metrics
              })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/machine-learning/evaluate', methods=['POST'])
def evaluate_debate():
    """Uses the Trained ML model to score the AI's arguments."""
    data = request.json
    advocate_text = data.get('advocate_text')
    challenger_text = data.get('challenger_text')
    
    advocate_score=ml_judge.predict_score(advocate_text)
    challenger_score=ml_judge.predict_score(challenger_text)

    if advocate_score > challenger_score:
        winner = "Advocate"
    elif challenger_score > advocate_score:
        winner = "Challenger"
    else:
        winner = "Tie"
   
    return jsonify({
        "winner": winner,
          "advocate_score": round(advocate_score,2), 
          "challenger_score": round(challenger_score,2)})

if __name__ == '__main__':
    print("🚀 AI Server running on http://127.0.0.1:5000")
    print("Ensure Ollama is running locally on port 11434!")
    app.run(debug=True, port=5000)
