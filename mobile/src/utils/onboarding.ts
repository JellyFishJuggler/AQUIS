import AsyncStorage from "@react-native-async-storage/async-storage";

const KEY_NAME = "aquis_user_name";
const KEY_COMPLETE = "aquis_onboarding_complete";

export async function getOnboardingState() {
  const [name, complete] = await AsyncStorage.multiGet([
    KEY_NAME,
    KEY_COMPLETE,
  ]);
  return {
    name: name[1],
    complete: complete[1] === "true",
  };
}

export async function saveOnboardingName(name: string) {
  await AsyncStorage.setItem(KEY_NAME, name);
  await AsyncStorage.setItem(KEY_COMPLETE, "true");
}

export async function getStoredUserName(): Promise<string | null> {
  return AsyncStorage.getItem(KEY_NAME);
}
