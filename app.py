import numpy as np
import pandas as pd
import yfinance as yf
from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import streamlit as st

 
model = load_model('Abdul_FUDMA_2026Bitcoin_Price_prediction_Model.keras')

st.header('Topic: A Machine Learning Framework For Cryptocurrency Price Prediction With Sentiment Analysis. \nBy Abdullahi Salisu')

st.subheader('Cryptocurrency Price Data')

data = yf.download('BTC-USD', '2015-01-01', '2026-01-01', multi_level_index=False)
data = data.reset_index()
st.write(data)

st.subheader('Bitcoin Line Chart')
chart_data = data.drop(columns=['Date', 'High', 'Low', 'Open', 'Volume'])
st.line_chart(chart_data)

data = data[['Close']]

train_data = data[:-100]
test_data = data[-200:]

scaler = MinMaxScaler(feature_range=(0,1))
train_data_scale = scaler.fit_transform(train_data)
test_data_scale = scaler.transform(test_data)

base_days = 100

x = []
y = []
for i in range(base_days, test_data_scale.shape[0]):
  x.append(test_data_scale[i-base_days: i])
  y.append(test_data_scale[i, 0])

x, y = np.array(x), np.array(y)
x = np.reshape(x, (x.shape[0], x.shape[1], 1))

st.subheader('Predicted Price vs Original Pice')
pred = model.predict(x)
pred = scaler.inverse_transform(pred)
preds = pred.reshape(-1,1)
ys = scaler.inverse_transform(y.reshape(-1,1))
preds = pd.DataFrame(preds, columns=['Predicted Price'])
ys = pd.DataFrame(ys, columns=['Original Price'])
chart_data = pd.concat((preds, ys), axis=1)
st.write(chart_data)
st.subheader('Predicted Price vs Original Pice Chart')
st.line_chart(chart_data)

m = y
z= []
future_days = 14
for i in range(base_days, len(m)+future_days):
    m = m.reshape(-1,1)
    inter = [m[-base_days:,0]]
    inter = np.array(inter)
    inter = np.reshape(inter, (inter.shape[0], inter.shape[1],1))
    pred = model.predict(inter)
    m = np.append(m ,pred)
    z = np.append(z, pred)

st.header(f'Future Cryptocurrency Price Prediction. In the next {future_days} days')
z = np.array(z)
z = scaler.inverse_transform(z.reshape(-1,1))
st.line_chart(z)