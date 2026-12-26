import pandas as pd
data = pd.read_csv("US_Accidents_March23.csv",nrows=10000)
print(data.shape)

#dataset information:
print("\ndata info : ",data.info())
print(data.head())

#check_duplicates:
duplicate = data.duplicated().sum()
print("duplicate count : ",duplicate)

#if data have duplicates drop them:
data = data.drop_duplicates()
print("shape after removing duplicates : ",data.shape)

#missing values:
missing_count = data.isnull().sum()
miss_percent = (missing_count/len(data))*100
miss_report= pd.DataFrame({
    "missing_count":missing_count,
    "miss_percent":miss_percent
})
miss_report = miss_report[miss_report["missing_count"]>0].sort_values(by = "miss_percent",ascending= False)
print(miss_report)

#drop unecesary cols:
cols_to_drop = ["ID","End_Lat","End_Lng","Description","Street","Country","Airport_Code"]
data = data.drop(cols_to_drop,errors="ignore") 
print(data.shape)

#data conversion:
data['Start_Time'] = pd.to_datetime(data['Start_Time'],errors="coerce")
data['End_Time'] = pd.to_datetime(data['End_Time'],errors="coerce")

data['Start_hrs'] = data['Start_Time'].dt.hour
data['Start_day'] = data['Start_Time'].dt.day_of_week
data['Start_month'] = data['Start_Time'].dt.month
data = data.drop(
    columns=["Start_Time","End_Time"],
    errors="ignore"
)

numerical_val = data.select_dtypes(
    include=["int64","float64"]
).columns
categorical_val = data.select_dtypes(
    include=["object"]
).columns
for column in numerical_val:
    if column!="Severity":
        data[column]=data[column].fillna(data[column].median())
for column in categorical_val:
    mode_value = data[column].mode()
    if not mode_value.empty:
        data[column]=data[column].fillna(mode_value[0])

print("after handle missing values :",data.isnull().sum())
print(data.info)
#save clean file:
data.to_csv("roadsafe_cleaned.csv",
            index = False
            )
print("\n clean dataset saved sucessfully")

#encode features:
data=pd.read_csv("roadsafe_cleaned.csv")

boolean_cols = data.select_dtypes(
    include=["bool"]
).columns
for column in boolean_cols:
    data[column] = data[column].astype("int")
    if "Sunrise_Sunset" in data.columns:
        data["Sunrise_Sunset"]=(data["Sunrise_Sunset"].astype("string").str.strip()
                                .str.lower()
                                .map({"day":0,"night":1}))

categorical_columns = []
for column in ['Weather_Condition','Wind_Direction']:
    if column in data.columns:
        categorical_columns.append(column)
data = pd.get_dummies(data,columns = categorical_columns,dtype=int)

remaining_cols = data.select_dtypes(include=["object","string"]).columns
print("\n remain cols:",remaining_cols.to_list())
print("\n boolean columns : ",boolean_cols)
print("\n categorical columns :",categorical_columns)


#feature selection:
candidate_features = [
    "Start_Lat","Start_Lng","Distance(mi)","Temperature(F)","Humidity(%)","Visibility(mi)","Wind_Speed(mph)",
    "Start_hrs","Start_day","Start_month","Amenity","Bump","Crossing","Give_Way","Junction","No_Exit","Railway",
    "Roundabout","Station","Stop","Traffic_Calming","Traffic_Signal","Turning_Loop","Sunrise_Sunset"
]
encoded_features = []
for column in data.columns:
    if column.startswith("Weather_Condition_"):
        encoded_features.append(column)
    elif column.startswith("Weather_Direction_"):
        encoded_features.append(column)

selected_features =[]
for column in candidate_features:
    selected_features.append(column)

selected_features.extend(encoded_features)

x = data[selected_features]
y = data["Severity"]
print("\n",selected_features)
print("\n x shape : ",x.shape)
print("\n y shape : ",y.shape)

final_data = pd.concat([x,y],axis = 1)
final_data.to_csv("roadsafe_features.csv",index = False)
print("saved sucessfully!!")
