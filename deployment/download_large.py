from pathlib import Path
from deployment import download_demo_data as d

d.OUT_DIR = Path("demo_data") / "large"
d.TOPICS = """Gout;Glaucoma;Cataract;Psoriasis;Eczema;Shingles;Measles;Chickenpox;Mumps;Rubella;
Whooping Cough;Tetanus;Rabies;Dengue;Cholera;Typhoid Fever;Meningitis;Hepatitis A;HIV;Lyme Disease;
Celiac Disease;Crohn's Disease;Ulcerative Colitis;Irritable Bowel Syndrome;GERD;Appendicitis;Gallstones;
Kidney Stones;Urinary Tract Infections;Constipation;Diarrhea;Hemorrhoids;Parkinson's Disease;
Alzheimer's Disease;Multiple Sclerosis;Cerebral Palsy;Autism Spectrum Disorder;
Attention Deficit Hyperactivity Disorder;Bipolar Disorder;Schizophrenia;Insomnia;Lupus;Fibromyalgia;
Scoliosis;Back Pain;Fractures;Hemophilia;Sickle Cell Disease;Leukemia;Lymphoma;Skin Cancer;Melanoma;
Prostate Cancer;Cervical Cancer;Ovarian Cancer;Stomach Cancer;Liver Cancer;Pancreatic Cancer;
Heart Failure;Arrhythmia;Atherosclerosis;Deep Vein Thrombosis;Pulmonary Embolism;COPD;Cystic Fibrosis;
Bronchitis;Sinusitis;Tonsillitis;Ear Infections;Common Cold;Hay Fever;Hives;Acne;Rosacea;Vitiligo;
Head Lice;Scabies;Ringworm;Athlete's Foot;Conjunctivitis;Macular Degeneration;Hearing Disorders;
Tinnitus;Gum Disease;Tooth Decay;Menopause;Endometriosis;Infertility;Vitamin D Deficiency;Dehydration;
Heat Illness;Frostbite;Burns;Concussion;Food Poisoning;Lactose Intolerance;Cirrhosis;Fatty Liver Disease"""
d.TOPICS = [t.strip() for t in d.TOPICS.split(";") if t.strip()]
d.main()
