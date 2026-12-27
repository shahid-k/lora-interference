from beam import function

@function(gpu="RTX4090")
def handler():
    import subprocess
    return subprocess.check_output(["nvidia-smi"], text=True)

if __name__ == "__main__":
    print(handler.remote())
