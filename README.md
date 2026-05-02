# Project Structure
## src/fsdl_practice/ --> the library
Reusable code: model classes, datasets classes, transformers, training loop, utilities, etc. Single source of truth, imported by everything else. Never imports from elsewhere. 

### src/fsdl_practice/models.py
Model architectures. 

### src/fsdl_practice/data.py 
Data loaders