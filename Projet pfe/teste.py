import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from flask import Flask, render_template, request, session
app = Flask(__name__)


# # Chemin vers le modèle (raw string pour éviter les erreurs de chemin)
model_path = 'C:\\Users\\zaid akhatar\\tets\\qwen-finetuned'
app.secret_key = "123456"
# # Charger le modèle et le tokenizer
model = AutoModelForCausalLM.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

@app.route("/", methods=["GET", "POST"])
def index():
    if "history" not in session:
        session["history"] = []

    response = None
    if request.method == "POST":
        user_prompt = request.form.get("prompt", "Aucune donnée reçue")
        prompt = f"Instruction: {user_prompt} \nRéponse:"
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_length=100,
                temperature=0.1,
                top_p=0.9,
                do_sample=True,
                num_return_sequences=1
            )
        generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        response = generated_text.replace(prompt, "").strip()

        session["history"].append({"user": user_prompt, "bot": response})
        session.modified = True 

    return render_template("teste.html", history=session["history"])

if __name__ == "__main__":
    app.run(debug=True)

