export const state = { image: null, listeners: [] };
export const onImage = (fn) => state.listeners.push(fn);
