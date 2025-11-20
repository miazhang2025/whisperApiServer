from flask import Flask, request, jsonify
import whisper
import tempfile
import os
import traceback

app = Flask(__name__)

# Load the model once at startup
print("Loading Whisper model...")
model = whisper.load_model("base")
print("Model loaded successfully!")

@app.route('/v1/audio/transcriptions', methods=['POST'])
def transcribe():
    try:
        print("Received transcription request")
        
        if 'file' not in request.files:
            print("Error: No file in request")
            return jsonify({'error': 'No file provided'}), 400
        
        audio_file = request.files['file']
        print(f"File received: {audio_file.filename}")
        
        # Save temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as temp_file:
            audio_file.save(temp_file.name)
            temp_path = temp_file.name
            print(f"Saved to: {temp_path}")
        
        try:
            # Transcribe
            print("Starting transcription...")
            result = model.transcribe(temp_path)
            print(f"Transcription result: {result['text']}")
            return jsonify({'text': result['text']})
        finally:
            # Clean up
            if os.path.exists(temp_path):
                os.unlink(temp_path)
                print("Temp file cleaned up")
    
    except Exception as e:
        print(f"ERROR: {str(e)}")
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=9000, debug=True)