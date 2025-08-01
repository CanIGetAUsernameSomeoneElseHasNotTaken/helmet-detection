# Motorcycle Safety Helper

This project helps to reinforce motorbike safety by detecting when a motorbike is present, then detecting whether or not the
rider is wearing a helmet

the image i used has a motercycle with people standing around it 

essentially, the code uses the onnx and jetson inference repositories and with a parse argument it can store user inputs like the output filename.
important commands to run:

enter docker:
./docker/run.sh

cd into detection:
cd python/training/detection

begin training:
python3 train_ssd.py --dataset-type=open_images --datasets=data/helmet-detection --num-epochs 100 --model-dir=models/helmet-detection-model

resume training:
python3 train_ssd.py --dataset-type=open_images --datasets=data/helmet-detection --num-epochs 100 --model-dir=models/helmet-detection-model --resume=(path to most recent epoch)

cd into ssd
cd python/training/detection/ssd

run with an image:
detectnet --model=$NET/ssd-mobilenet.onnx --labels=$NET/labels.txt --input-blob=input_0 --output-cvg=scores --output-bbox=boxes $DATASET/validation/477ab6b26dd5a667.jpg output.jpg