Own MACE models for EnGOAT (for example fine-tuned MACE-MP-0 models)

Every *.model file in this folder appears in the CIF window as a method for the Li+ and Na+ probes:
    LATP-finetuned.model  ->  "MACE: LATP-finetuned"

The installer build (packaging\build.bat) includes the files of this folder, so everyone who installs EnGOAT
has the same models. Save the model with the mace-torch version of the build (or an older one).
A model with several heads (multihead fine-tuning) uses the head "Default", otherwise its own head (not "pt_head").
