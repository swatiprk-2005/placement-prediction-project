from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model
model = joblib.load(r"C:\Users\win-11\Desktop\placement prediction system project\model\model_rfr.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/contact")
def contact():
    return render_template("contact.html")


@app.route("/predict", methods=["POST"])
def predict():

    if request.method == "POST":

        # Get data from the form
        cgpa = float(request.form["CGPA"])
        internships = int(request.form["Internships"])
        projects = int(request.form["Projects"])
        workshops = int(request.form["Workshops_Certifications"])
        aptitude = float(request.form["AptitudeTestScore"])
        softskills = float(request.form["SoftSkillsRating"])
        extracurricular = int(request.form["ExtracurricularActivities"])
        placement_training = int(request.form["PlacementTraining"])
        ssc = float(request.form["SSC_Marks"])
        hsc = float(request.form["HSC_Marks"])

        # Arrange features in the SAME ORDER as used during training
        features = np.array([[

            cgpa,
            internships,
            projects,
            workshops,
            aptitude,
            softskills,
            extracurricular,
            placement_training,
            ssc,
            hsc

        ]])

        # Predict
        prediction = model.predict(features)[0]

        # Convert prediction to text
        if prediction == 1:
            result = "🎉 Congratulations! Student is Likely to be Placed."
        else:
            result = "❌ Student is Not Likely to be Placed."

        return render_template("result.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)