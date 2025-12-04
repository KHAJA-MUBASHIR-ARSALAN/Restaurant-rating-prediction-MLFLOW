import mlflow
print("printing path")
print(mlflow.get_tracking_uri())
print("\n")

mlflow.set_tracking_uri("http://127.0.0.1:5000")


print("printing new path")
print(mlflow.get_tracking_uri())
print("\n")