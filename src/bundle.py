"""bundle.py job.sh : one self-contained script (sources + job) to upload to a Colab session."""
import sys, glob
o = "".join(f"cat > {f} <<'EOF_{i}'\n{open(f).read()}\nEOF_{i}\n" for i, f in enumerate(["wave.cu"] + glob.glob("*_gpu.py")))
open("../results/job.sh", "w").write(o + open(sys.argv[1]).read())
