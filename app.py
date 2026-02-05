from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load model
model = pickle.load(open("savedmodel.sav", "rb"))

# Load dataset (for lag calculation)
df = pd.read_csv(r"C:\Users\sushm\Downloads\Supplement_Sales_Weekly_Expanded.csv")
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

# Clean data
df['Units Sold'] = df['Units Sold'].fillna(0)
df['Units Returned'] = df['Units Returned'].fillna(0)
df['Discount'] = df['Discount'].fillna(0)
df['Revenue'] = df['Revenue'].fillna(0)
df['Price'] = df['Price'].fillna(0)

# Sort for lag features
df = df.sort_values(['Product Name', 'Date'])

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    # Get user inputs
    product = request.form['Product_Name']
    category = request.form['Category']
    location = request.form['Location']
    platform = request.form['Platform']
    discount = float(request.form['Discount'])
    units_returned = float(request.form['Units_Returned'])
    price = float(request.form['Price'])

    # Filter past records of the same product
    history = df[df['Product Name'] == product].sort_values("Date")
    if history.empty:
        return "<h2>error: Product not found in dataset.</h2>"\
        "<p>check Product Namespelling exactlyas in CSV.</p>"

    if len(history) < 3:
        return "<h2>error: not enough history to compute lag feayures.</h2>" \
        "<p>this product has less than 3 weeks of data.</p>"

    # Calculate lag values
    lag_1 = history['Units Sold'].iloc[-1]
    lag_2 = history['Units Sold'].iloc[-2]
    lag_3 = history['Units Sold'].iloc[-3]
    ma_3 = history['Units Sold'].tail(3).mean()

    # Today's date → create time features
    today = pd.Timestamp.today()

    week = today.isocalendar().week
    month = today.month
    year = today.year
    day_of_week = today.dayofweek
    is_weekend = 1 if day_of_week in [5, 6] else 0

    # Create the model input row
    input_data = pd.DataFrame([{
        'Product Name': product,
        'Category': category,
        'Location': location,
        'Platform': platform,
        'Units Returned': units_returned,
        'Discount': discount,
        'Price': price,
        'lag_1': lag_1,
        'lag_2': lag_2,
        'lag_3': lag_3,
        'ma_3': ma_3,
        'week': week,
        'month': month,
        'year': year,
        'day_of_week': day_of_week,
        'is_weekend': is_weekend
    }])

    # Predict
    prediction = model.predict(input_data)[0]

    return f"<h2>Predicted Sales for Next Week: {prediction:.2f}</h2>"

if __name__ == "__main__":
    app.run(debug=True)
