---
title: World Models
date: 2026-05-03
author: Mohit
---

# World models
Any environment where you can represent world and can do simulation in it is called a world model .. so these video model also have emergent capabilities where they can learn physics .. that is more like an emergant capability that we got in training and no model was trained for it 
so some of the common world model now are used in self-driving like comma-ai where they are using a video DiT model as its world model that acts as an simulator here

Link : https://huggingface.co/commaai/worldmodel-4B

Tesla also uses something similar here

These are used mostly in real world robotic systems where we need some system to actually interfere in real world ... and that requires a complex RL env 
World models are an RL env for robotics ... nothing else 

## Policy model 
This model role is to predict action, so it learns this from pretraining and outputs decent scores here and it trained on past historical values here

## Reinforcement learning
Once we get good policy model we then use that in the world model so that we can simulate how its working and can improve our policy there before starting testing it in the real world 


# Types of World Model 

1. WAM : world action model, this jointly produces action that are then run inside the world model
2. WM + policy : common method used in comma , tesla etc
3. 


# Jepa

Its a way / framework ( emphasised by yann le cun ) that works autoregressively (that is we pass in last x frame and model predicts x_t+1 frame) and 

World model usually cares about dynamics, causality, and actions

so a world models learns next state must we consistent with the world rules ( a ball in air must come down also ) 
Action conditioning in the predictor model 

<img width="1292" height="686" alt="image" src="https://github.com/user-attachments/assets/743ec589-eb15-4b19-b31d-fa92c63f66f8" />
