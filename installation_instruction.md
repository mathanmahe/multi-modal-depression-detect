# Guide for installing modules for the project model (Tested on Apple M2 2023 MacBook Air)
### To get this to work you need to install [Rosetta](https://support.apple.com/en-us/102527)

1) Create conda environment and activate.
    ```
    conda create -n bipolar_env 
    ```

2) Emulate x86_64 architecture. Run:

    ```
    conda config --env --set subdir osx-64 
    conda install python=3.7
    ```

3) Add channels to conda so we can search for the modules (this may raise a warning, that's okay).
    ```
    conda config --env --add channels conda-forge 
    conda config --env --add channels apple 
    conda config --env --add channels menpo
    ```

4) Start installing modules (I recommend installing one at a time to easily pinpoint any errors). Here is what worked for me:

   - [x] ``` conda install -y gensim=3.4.0 ```
   - [x] ``` conda install -y jupyter==1.0.0 ```
   - [x] ``` conda isntall -y jupyterlab==0.35.4 ```
   - [x] ``` conda install -y Keras==2.2.4 ```
   - [x] ``` conda install -y Keras-Applications==1.0.7 ```
   - [x] ``` conda install -y keras-metrics==1.1.0 ```
   - [x] ``` conda install -y Keras-Preprocessing==1.0.9 ```
   - [x] ``` conda install -y matplotlib==3.0.3 ```
   - [x] ``` conda install -y numpy==1.16.2 ```
> [!CAUTION]
> - [ ] ``` conda install -y opencv-python==2.4.9 ```  does not work. Instead
> - [x] ``` conda install -y opencv ```
   
   - [x] ``` conda install -y pandas==0.24.2 ```
   - [x] ``` conda install -y plotly==4.0.0 ```
   - [x] ``` conda install -y progressbar2==3.37.1 ```
   - [x] ``` conda install -y scikit-learn==0.20.3 ```
   - [x] ``` conda install -y scipy==1.2.1 ``` (Will raise warning, that's okay)
   - [x] ``` conda install -y tensorboard==1.13.1 ```
   - [x] ``` conda install -y tensorflow==1.13.1 ```
   - [x] ``` conda install -y tensorflow-estimator==1.13.0 ```

5) Or simply run ```conda install --file requirements.txt``` to install everything at once.